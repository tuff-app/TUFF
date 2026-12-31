import Foundation
import Testing
@testable import TUFFCommandCore

/// Answers `ping` at once and never answers `tools/call`.
private final class StubServer: URLProtocol, @unchecked Sendable {
    nonisolated(unsafe) static var stopped = DispatchSemaphore(value: 0)
    nonisolated(unsafe) static var started = DispatchSemaphore(value: 0)
    private var isChat = false

    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
        var body = Data()
        if let stream = request.httpBodyStream {
            stream.open()
            var buffer = [UInt8](repeating: 0, count: 4096)
            while case let count = stream.read(&buffer, maxLength: buffer.count), count > 0 {
                body.append(contentsOf: buffer.prefix(count))
            }
        }
        let message = (try? JSONSerialization.jsonObject(with: body)) as? [String: Any]
        if message?["method"] as? String == "tools/call" {
            isChat = true
            Self.started.signal()
            return
        }
        let reply = try! JSONSerialization.data(withJSONObject: [
            "jsonrpc": "2.0", "id": message?["id"] ?? NSNull(), "result": [String: Any](),
        ], options: .prettyPrinted)
        client?.urlProtocol(self, didReceive: HTTPURLResponse(
            url: request.url!, statusCode: 200, httpVersion: nil, headerFields: nil)!,
            cacheStoragePolicy: .notAllowed)
        client?.urlProtocol(self, didLoad: reply)
        client?.urlProtocolDidFinishLoading(self)
    }

    override func stopLoading() { if isChat { Self.stopped.signal() } }
}

@Suite("MCP stdio bridge", .serialized)
struct MCPBridgeTests {
    private let chat = #"{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"chat"}}"#
    private let ping = #"{"jsonrpc":"2.0","id":"p","method":"ping"}"#

    private func bridge(_ output: Pipe) -> MCPStdioBridge {
        StubServer.stopped = DispatchSemaphore(value: 0)
        StubServer.started = DispatchSemaphore(value: 0)
        let configuration = URLSessionConfiguration.ephemeral
        configuration.protocolClasses = [StubServer.self]
        return MCPStdioBridge(endpoint: URL(string: "http://127.0.0.1:1/mcp")!, apiKey: nil,
                              output: output.fileHandleForWriting, configuration: configuration)
    }

    @Test("A ping is answered while a chat runs, and cancelling the chat stops it without a reply",
          .timeLimit(.minutes(1)))
    func pingAndCancelDuringAChat() throws {
        let output = Pipe()
        var step = 0
        var pingReply = Data()
        bridge(output).run {
            step += 1
            switch step {
            case 1: return chat
            case 2: return ping
            case 3:
                StubServer.started.wait()
                pingReply = output.fileHandleForReading.availableData
                return #"{"jsonrpc":"2.0","method":"notifications/cancelled","params":{"requestId":7}}"#
            default:
                StubServer.stopped.wait()
                return nil
            }
        }
        try output.fileHandleForWriting.close()
        let lines = String(decoding: pingReply, as: UTF8.self).split(separator: "\n")
        #expect(lines.count == 1)
        let reply = try JSONSerialization.jsonObject(with: Data(try #require(lines.first).utf8)) as? [String: Any]
        #expect(reply?["id"] as? String == "p")
        #expect(output.fileHandleForReading.readDataToEndOfFile().isEmpty)
    }

    @Test("A chat stops when the client goes away", .timeLimit(.minutes(1)))
    func clientGoesAway() throws {
        let output = Pipe()
        var sent = false
        bridge(output).run {
            if sent {
                StubServer.started.wait()
                try? output.fileHandleForReading.close()
                return nil
            }
            sent = true
            return chat
        }
        StubServer.stopped.wait()
    }
}
