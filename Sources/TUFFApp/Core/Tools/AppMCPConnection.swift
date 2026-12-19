import Darwin
import Foundation
import TUFFInferenceTypes

final class AppMCPConnection: @unchecked Sendable {
    let serverName: String
    let signature: String
    private let timeouts: AppMCPTimeouts
    private let process = Process()
    private let inputPipe = Pipe()
    private let outputPipe = Pipe()
    private let writeQueue = DispatchQueue(label: "tuff.mcp.write")
    private let readerQueue = DispatchQueue(label: "tuff.mcp.read")
    private let stateLock = NSLock()
    private let writeLock = NSLock()
    private var buffer = Data()
    private var nextID: Int64 = 0
    private var pending: [Int64: Pending] = [:]
    private var closed = false
    private var closeError: (any Error)?

    private struct Pending {
        let continuation: CheckedContinuation<JSONValue, any Error>
    }

    private static let maximumLineBytes = 1 << 20

    private init(serverName: String, signature: String, timeouts: AppMCPTimeouts) {
        self.serverName = serverName
        self.signature = signature
        self.timeouts = timeouts
    }

    var isClosed: Bool {
        stateLock.withLock { closed }
    }

    static func start(serverName: String,
                      config: AppMCPServerConfig,
                      signature: String,
                      environment: [String: String],
                      executable: URL,
                      timeouts: AppMCPTimeouts) async throws -> AppMCPConnection {
        let connection = AppMCPConnection(serverName: serverName, signature: signature, timeouts: timeouts)
        _ = fcntl(connection.inputPipe.fileHandleForWriting.fileDescriptor, F_SETNOSIGPIPE, 1)
        let process = connection.process
        process.executableURL = executable
        process.arguments = config.arguments
        process.environment = environment
        process.standardInput = connection.inputPipe
        process.standardOutput = connection.outputPipe
        process.standardError = FileHandle.nullDevice
        try await connection.launch()
        connection.readerQueue.async { [weak connection] in
            connection?.readLoop()
        }
        do {
            let result = try await connection.request(
                method: "initialize",
                params: .object([
                    "protocolVersion": .string(AppMCPProtocol.preferredVersion),
                    "capabilities": .object([:]),
                    "clientInfo": .object([
                        "name": .string("TUFF"),
                        "version": .string("1.0"),
                    ]),
                ]),
                timeout: timeouts.initialize)
            guard case .object(let body) = result,
                  case .string(let version)? = body["protocolVersion"],
                  AppMCPProtocol.supportedVersions.contains(version) else {
                throw AppMCPError.protocolError(
                    "unsupported protocol version in initialize response")
            }
            connection.sendNotification("notifications/initialized", params: nil)
            return connection
        } catch {
            connection.shutdown()
            throw error
        }
    }

    private func launch() async throws {
        let process = self.process
        let launchTimeout = timeouts.launch
        do {
            let ran = try await withThrowingTaskGroup(of: Bool.self) { group -> Bool in
                group.addTask {
                    try process.run()
                    return true
                }
                group.addTask {
                    try? await Task.sleep(for: .seconds(launchTimeout))
                    return false
                }
                let first = try await group.next() ?? false
                group.cancelAll()
                return first
            }
            guard ran else {
                terminateProcess()
                throw AppMCPError.timeout("launch")
            }
        } catch let error as AppMCPError {
            terminateProcess()
            throw error
        } catch {
            terminateProcess()
            throw AppMCPError.launchFailed("\(error)")
        }
    }

    func listTools() async throws -> [AppMCPRawTool] {
        var tools: [AppMCPRawTool] = []
        var cursor: String?
        var seenCursors = Set<String>()
        for _ in 0..<100 {
            let params: JSONValue = cursor.map { .object(["cursor": .string($0)]) }
                ?? .object([:])
            let result = try await request(method: "tools/list", params: params,
                                           timeout: timeouts.listTools)
            guard case .object(let body) = result,
                  case .array(let items)? = body["tools"] else {
                throw AppMCPError.protocolError("tools/list result does not contain a tools array")
            }
            for item in items {
                guard case .object(let tool) = item,
                      case .string(let name)? = tool["name"],
                      !name.isEmpty, name.count <= 256 else {
                    throw AppMCPError.protocolError("tools/list returned an invalid tool")
                }
                let description: String
                if case .string(let text)? = tool["description"] {
                    description = text
                } else {
                    description = ""
                }
                let schema: JSONValue
                if case .object(let object)? = tool["inputSchema"] {
                    schema = .object(object)
                } else {
                    schema = .object(["type": .string("object")])
                }
                tools.append(AppMCPRawTool(name: name, description: description, inputSchema: schema))
            }
            if case .string(let next)? = body["nextCursor"], !next.isEmpty {
                guard seenCursors.insert(next).inserted else {
                    throw AppMCPError.protocolError("tools/list repeated a pagination cursor")
                }
                cursor = next
            } else {
                break
            }
        }
        return tools
    }

    func callTool(name: String, arguments: JSONValue) async throws -> String {
        let result = try await request(
            method: "tools/call",
            params: .object(["name": .string(name), "arguments": arguments]),
            timeout: timeouts.callTool)
        guard case .object(let body) = result else {
            throw AppMCPError.protocolError("tools/call result is not an object")
        }
        var parts: [String] = []
        if case .array(let content)? = body["content"] {
            for item in content {
                guard case .object(let entry) = item,
                      case .string(let type)? = entry["type"] else {
                    throw AppMCPError.protocolError("tools/call returned invalid content")
                }
                guard type == "text" else {
                    throw AppMCPError.nonTextResult(
                        "content type \(type) is not supported; only text results are supported.")
                }
                guard case .string(let text)? = entry["text"] else {
                    throw AppMCPError.protocolError("text content has no text")
                }
                parts.append(text)
            }
        }
        let text = parts.joined(separator: "\n")
        if case .bool(true)? = body["isError"] {
            throw AppMCPError.toolFailed(text.isEmpty ? "Tool failed." : text)
        }
        return text
    }

    func request(method: String, params: JSONValue, timeout: TimeInterval) async throws -> JSONValue {
        let id = stateLock.withLock { () -> Int64 in
            nextID += 1
            return nextID
        }
        let timeoutTask = Task { [weak self] in
            try? await Task.sleep(for: .seconds(timeout))
            guard !Task.isCancelled else { return }
            self?.failPending(id: id, error: AppMCPError.timeout(method), sendCancel: true)
        }
        defer { timeoutTask.cancel() }
        return try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { continuation in
                stateLock.lock()
                if closed {
                    let error = closeError ?? AppMCPError.serverStopped(serverName)
                    stateLock.unlock()
                    continuation.resume(throwing: error)
                    return
                }
                if Task.isCancelled {
                    stateLock.unlock()
                    continuation.resume(throwing: CancellationError())
                    return
                }
                pending[id] = Pending(continuation: continuation)
                send(.object([
                    "jsonrpc": .string("2.0"),
                    "id": .integer(id),
                    "method": .string(method),
                    "params": params,
                ]))
                stateLock.unlock()
            }
        } onCancel: {
            timeoutTask.cancel()
            self.failPending(id: id, error: CancellationError(), sendCancel: true)
        }
    }

    private func failPending(id: Int64, error: any Error, sendCancel: Bool) {
        stateLock.lock()
        let request = pending.removeValue(forKey: id)
        let open = !closed
        stateLock.unlock()
        if sendCancel, open {
            sendCancellation(id: id)
        }
        request?.continuation.resume(throwing: error)
    }

    private func sendCancellation(id: Int64) {
        send(.object([
            "jsonrpc": .string("2.0"),
            "method": .string("notifications/cancelled"),
            "params": .object([
                "requestId": .integer(id),
                "reason": .string("cancelled by client"),
            ]),
        ]))
    }

    private func sendNotification(_ method: String, params: JSONValue?) {
        var message: [String: JSONValue] = [
            "jsonrpc": .string("2.0"),
            "method": .string(method),
        ]
        if let params { message["params"] = params }
        send(.object(message))
    }

    private func send(_ message: JSONValue) {
        guard let data = try? JSONEncoder().encode(message) else { return }
        var encoded = data
        encoded.append(0x0A)
        let line = encoded
        writeQueue.async { [weak self] in
            guard let self else { return }
            self.writeLock.lock()
            defer { self.writeLock.unlock() }
            guard !self.isClosed else { return }
            do {
                try self.inputPipe.fileHandleForWriting.write(contentsOf: line)
            } catch {
                self.finish(error: AppMCPError.serverStopped("could not write to server"))
            }
        }
    }

    private func readLoop() {
        while true {
            let data = outputPipe.fileHandleForReading.availableData
            if data.isEmpty {
                finish(error: AppMCPError.serverStopped("\(serverName) exited"))
                return
            }
            buffer.append(data)
            while let newline = buffer.firstIndex(of: 0x0A) {
                let line = buffer.subdata(in: buffer.startIndex..<newline)
                buffer.removeSubrange(buffer.startIndex...newline)
                if !line.isEmpty, line.contains(where: { $0 != 0x20 && $0 != 0x09 && $0 != 0x0D }) {
                    handle(line: line)
                    if isClosed { return }
                }
            }
            if buffer.count > Self.maximumLineBytes {
                finish(error: AppMCPError.malformedMessage("line exceeds \(Self.maximumLineBytes) bytes"))
                return
            }
        }
    }

    private func handle(line: Data) {
        guard let decoded = try? JSONDecoder().decode(JSONValue.self, from: line),
              case .object(let message) = decoded else {
            finish(error: AppMCPError.malformedMessage("invalid JSON"))
            return
        }
        if let method = message["method"] {
            guard case .string(let name) = method else {
                finish(error: AppMCPError.malformedMessage("method is not a string"))
                return
            }
            if let id = message["id"], id != .null {
                if name == "ping" {
                    send(.object([
                        "jsonrpc": .string("2.0"),
                        "id": id,
                        "result": .object([:]),
                    ]))
                } else {
                    send(.object([
                        "jsonrpc": .string("2.0"),
                        "id": id,
                        "error": .object([
                            "code": .integer(-32601),
                            "message": .string("Method not found"),
                        ]),
                    ]))
                }
            }
            return
        }
        guard let rawID = message["id"], let id = Self.integerID(rawID) else { return }
        stateLock.lock()
        let continuation = pending.removeValue(forKey: id)
        stateLock.unlock()
        guard let continuation else { return }
        if let error = message["error"] {
            var text = "JSON-RPC error"
            if case .object(let body) = error,
               case .string(let detail)? = body["message"], !detail.isEmpty {
                text = String(detail.prefix(500))
            }
            continuation.continuation.resume(throwing: AppMCPError.protocolError(text))
            return
        }
        continuation.continuation.resume(returning: message["result"] ?? .null)
    }

    private static func integerID(_ value: JSONValue) -> Int64? {
        switch value {
        case .integer(let number): number
        case .unsignedInteger(let number): Int64(exactly: number)
        case .number(let number): number == number.rounded() ? Int64(exactly: number) : nil
        case .decimal(let number): Int64(number.description)
        default: nil
        }
    }

    private func finish(error: any Error) {
        stateLock.lock()
        if closed {
            stateLock.unlock()
            return
        }
        closed = true
        closeError = error
        let all = pending
        pending.removeAll()
        stateLock.unlock()
        for entry in all.values {
            entry.continuation.resume(throwing: error)
        }
        terminateProcess()
    }

    private func terminateProcess() {
        try? inputPipe.fileHandleForWriting.close()
        if process.isRunning {
            process.terminate()
        }
    }

    func shutdown() {
        finish(error: AppMCPError.serverStopped("shut down"))
        if process.isRunning {
            process.terminate()
        }
        // Never spin on the main thread at quit. A server that has not exited
        // after terminate is killed immediately; it owns no user work at this
        // point.
        if process.isRunning {
            kill(process.processIdentifier, SIGKILL)
        }
    }
}

struct AppMCPRawTool: Equatable, Sendable {
    let name: String
    let description: String
    let inputSchema: JSONValue
}

enum AppMCPProtocol {
    static let preferredVersion = "2025-06-18"
    static let supportedVersions = ["2025-06-18", "2025-03-26", "2024-11-05"]
}
