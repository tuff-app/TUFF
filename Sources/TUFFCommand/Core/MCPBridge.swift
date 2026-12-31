import Foundation

/// Bridges newline-delimited JSON-RPC 2.0 MCP traffic on stdin/stdout to the
/// local TUFF HTTP server's `POST /mcp` endpoint.
///
/// Requests run side by side, so a long `chat` does not hold up a ping, and
/// `notifications/cancelled` closes the HTTP request, which stops the model.
public final class MCPStdioBridge: @unchecked Sendable {
    private let endpoint: URL
    private let apiKey: String?
    private let output: FileHandle
    private let session: URLSession
    private let unfinished = DispatchGroup()
    /// Guards `running`.
    private let lock = NSLock()
    /// Keeps each reply on its own line. Separate, because a client that is
    /// slow to read must still be able to cancel.
    private let outputLock = NSLock()
    private var running: [AnyHashable: URLSessionDataTask] = [:]

    public init(endpoint: URL, apiKey: String?, output: FileHandle = .standardOutput,
                configuration: URLSessionConfiguration = .ephemeral) {
        self.endpoint = endpoint
        self.apiKey = apiKey
        self.output = output
        // The server sends nothing until a reply is complete, which can take a
        // large model longer than any fixed wait. The client decides when to
        // give up.
        configuration.timeoutIntervalForRequest = 86_400
        configuration.httpMaximumConnectionsPerHost = 64
        session = URLSession(configuration: configuration)
    }

    /// Runs until `nextLine` returns nil, then waits for the replies still due.
    public func run(nextLine: () -> String? = { readLine() }) {
        while let line = nextLine() {
            let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
            if !trimmed.isEmpty { forward(trimmed) }
        }
        while unfinished.wait(timeout: .now() + 0.5) == .timedOut {
            // A client that has gone away closes its end of stdout. Leaving
            // then closes the requests, so the model stops too.
            // macOS reports that only when asked about writing.
            var descriptor = pollfd(fd: output.fileDescriptor, events: Int16(POLLOUT), revents: 0)
            _ = poll(&descriptor, 1, 0)
            if descriptor.revents & Int16(POLLHUP | POLLERR) != 0 { break }
        }
        session.invalidateAndCancel()
    }

    private func forward(_ line: String) {
        let body = Data(line.utf8)
        let message = (try? JSONSerialization.jsonObject(with: body)) as? [String: Any]
        // JSON values are immutable, so the reply handler may read this one.
        nonisolated(unsafe) let id = message?["id"]
        let isNotification = message != nil && id == nil
        if isNotification, message?["method"] as? String == "notifications/cancelled" {
            guard let target = (message?["params"] as? [String: Any])?["requestId"] as? AnyHashable else { return }
            lock.withLock { running[target] }?.cancel()
            return
        }

        var request = URLRequest(url: endpoint)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.setValue("application/json", forHTTPHeaderField: "Accept")
        if let apiKey, !apiKey.isEmpty {
            request.setValue("Bearer \(apiKey)", forHTTPHeaderField: "Authorization")
        }
        request.httpBody = body
        nonisolated(unsafe) let key = id as? AnyHashable
        unfinished.enter()
        let task = session.dataTask(with: request) { [self] data, response, error in
            defer { unfinished.leave() }
            let reply = isNotification ? nil : reply(to: id, data: data, response: response, error: error)
            if let key { lock.withLock { running[key] = nil } }
            if let reply { outputLock.withLock { output.write(reply + Data([0x0A])) } }
        }
        if let key { lock.withLock { running[key] = task } }
        task.resume()
    }

    /// The one line to send back, or nil for a request the client cancelled.
    private func reply(to id: Any?, data: Data?, response: URLResponse?, error: Error?) -> Data? {
        func failure(_ message: String) -> Data? {
            try? JSONSerialization.data(withJSONObject: [
                "jsonrpc": "2.0",
                "id": id ?? NSNull(),
                "error": ["code": -32000, "message": message],
            ] as [String: Any], options: [.sortedKeys])
        }
        if let error {
            if (error as? URLError)?.code == .cancelled { return nil }
            return failure("Could not reach TUFF server at \(endpoint.absoluteString): \(error.localizedDescription)")
        }
        let status = (response as? HTTPURLResponse)?.statusCode ?? 0
        let data = data ?? Data()
        guard status == 200 else {
            return failure("TUFF server returned HTTP \(status): \(String(decoding: data, as: UTF8.self))")
        }
        // Compact, because MCP over stdio puts each message on one line.
        guard let object = try? JSONSerialization.jsonObject(with: data),
              let compact = try? JSONSerialization.data(withJSONObject: object) else {
            return failure("TUFF server returned a reply that is not JSON")
        }
        return compact
    }
}
