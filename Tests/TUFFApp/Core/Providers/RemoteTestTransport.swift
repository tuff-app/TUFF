import Foundation
import Synchronization
@testable import TUFFAppCore

/// A provider transport that records every request and answers from a
/// script. No test using it touches the network.
final class RecordingRemoteTransport: RemoteHTTPTransport, Sendable {
    struct Reply: Sendable {
        var status = 200
        var headers: [String: String] = [:]
        var chunks: [Data] = []
        /// Wait this long after the headers before the first chunk.
        var delay: Duration = .zero
    }

    let requests = Mutex<[URLRequest]>([])
    private let replies: Mutex<[Reply]>

    init(_ replies: [Reply] = []) { self.replies = Mutex(replies) }

    static func sse(_ events: [String], status: Int = 200) -> Reply {
        Reply(status: status, chunks: events.map { Data(("data: " + $0 + "\n\n").utf8) })
    }

    var requestCount: Int { requests.withLock { $0.count } }

    private func next(_ request: URLRequest) -> Reply {
        requests.withLock { $0.append(request) }
        return replies.withLock { $0.isEmpty ? Reply(status: 500) : $0.removeFirst() }
    }

    func send(_ request: URLRequest, maximumBytes: Int) async throws -> (RemoteHTTPResponse, Data) {
        let reply = next(request)
        let data = reply.chunks.reduce(Data(), +)
        if data.count > maximumBytes { throw RemoteProviderError.responseTooLarge }
        return (RemoteHTTPResponse(status: reply.status, headers: reply.headers), data)
    }

    func stream(_ request: URLRequest) async throws -> (RemoteHTTPResponse, AsyncThrowingStream<Data, Error>) {
        let reply = next(request)
        let stream = AsyncThrowingStream<Data, Error> { continuation in
            let task = Task {
                if reply.delay > .zero { try? await Task.sleep(for: reply.delay) }
                for chunk in reply.chunks {
                    if Task.isCancelled { break }
                    continuation.yield(chunk)
                }
                continuation.finish()
            }
            continuation.onTermination = { _ in task.cancel() }
        }
        return (RemoteHTTPResponse(status: reply.status, headers: reply.headers), stream)
    }
}

extension RecordingRemoteTransport.Reply {
    static func sse(_ events: [String], status: Int = 200) -> Self {
        RecordingRemoteTransport.sse(events, status: status)
    }
}

func jsonObject(_ data: Data?) throws -> [String: Any] {
    try JSONSerialization.jsonObject(with: data ?? Data()) as? [String: Any] ?? [:]
}

func collect(_ stream: AsyncThrowingStream<RemoteStreamEvent, Error>) async throws -> [RemoteStreamEvent] {
    var events: [RemoteStreamEvent] = []
    for try await event in stream { events.append(event) }
    return events
}
