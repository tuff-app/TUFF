import Foundation

public struct RemoteHTTPResponse: Equatable, Sendable {
    public var status: Int
    /// Header names lowercased.
    public var headers: [String: String]

    public init(status: Int, headers: [String: String] = [:]) {
        self.status = status
        self.headers = headers
    }

    public var isSuccess: Bool { (200..<300).contains(status) }
}

/// HTTP for providers, behind a protocol so tests never touch the network.
public protocol RemoteHTTPTransport: Sendable {
    /// The whole body, refused past `maximumBytes`. For short requests:
    /// model lists and errors.
    func send(_ request: URLRequest, maximumBytes: Int) async throws -> (RemoteHTTPResponse, Data)
    /// The body as it arrives. Ending iteration early, or cancelling the
    /// iterating task, stops the HTTP request.
    func stream(_ request: URLRequest) async throws
        -> (RemoteHTTPResponse, AsyncThrowingStream<Data, Error>)
}

/// URLSession with nothing kept between requests: no cookies, no cache, no
/// credential storage, and no redirects, so a key never follows a 3xx to
/// another host.
public final class URLSessionRemoteTransport: NSObject, RemoteHTTPTransport, URLSessionTaskDelegate, @unchecked Sendable {
    public static let shared = URLSessionRemoteTransport()
    private var session: URLSession!

    public override init() {
        super.init()
        let configuration = URLSessionConfiguration.ephemeral
        configuration.httpCookieStorage = nil
        configuration.httpShouldSetCookies = false
        configuration.urlCache = nil
        configuration.urlCredentialStorage = nil
        configuration.requestCachePolicy = .reloadIgnoringLocalCacheData
        // The gap allowed between bytes. A local server loading a large
        // model can take minutes before its first one; the client's own
        // stall check is shorter and gives the clearer message.
        configuration.timeoutIntervalForRequest = 600
        configuration.timeoutIntervalForResource = 60 * 60
        configuration.waitsForConnectivity = false
        session = URLSession(configuration: configuration, delegate: self, delegateQueue: nil)
    }

    public func urlSession(_ session: URLSession, task: URLSessionTask,
                           willPerformHTTPRedirection response: HTTPURLResponse,
                           newRequest request: URLRequest) async -> URLRequest? {
        nil
    }

    public func send(_ request: URLRequest, maximumBytes: Int) async throws -> (RemoteHTTPResponse, Data) {
        let (bytes, response) = try await session.bytes(for: request)
        defer { bytes.task.cancel() }
        var data = Data()
        for try await byte in bytes {
            data.append(byte)
            if data.count > maximumBytes { throw RemoteProviderError.responseTooLarge }
        }
        return (Self.response(response), data)
    }

    public func stream(_ request: URLRequest) async throws
        -> (RemoteHTTPResponse, AsyncThrowingStream<Data, Error>) {
        let (bytes, response) = try await session.bytes(for: request)
        // Pulled, not pushed: the next chunk is read only when the consumer
        // asks for it, so a fast provider can't fill memory ahead of it.
        let reader = ChunkReader(bytes: bytes, maximumBytes: RemoteProviderClient.maximumStreamBytes)
        let stream = AsyncThrowingStream<Data, Error> { try await reader.next() }
        return (Self.response(response), stream)
    }

    /// Reads the body a line (or 16 KB) at a time and cancels the request
    /// when the stream that owns it goes away.
    private final class ChunkReader: @unchecked Sendable {
        private var iterator: URLSession.AsyncBytes.AsyncIterator
        private let task: URLSessionDataTask
        private let maximumBytes: Int
        private var received = 0

        init(bytes: URLSession.AsyncBytes, maximumBytes: Int) {
            iterator = bytes.makeAsyncIterator()
            task = bytes.task
            self.maximumBytes = maximumBytes
        }

        deinit { task.cancel() }

        func next() async throws -> Data? {
            var chunk = Data()
            chunk.reserveCapacity(4_096)
            do {
                while let byte = try await iterator.next() {
                    chunk.append(byte)
                    received += 1
                    guard received <= maximumBytes else {
                        task.cancel()
                        throw RemoteProviderError.responseTooLarge
                    }
                    // A line is the unit SSE needs; returning at each one
                    // keeps tokens moving without a chunk per byte.
                    if byte == 0x0A || chunk.count >= 16_384 { return chunk }
                }
            } catch {
                task.cancel()
                throw error
            }
            return chunk.isEmpty ? nil : chunk
        }
    }

    private static func response(_ response: URLResponse) -> RemoteHTTPResponse {
        guard let http = response as? HTTPURLResponse else { return RemoteHTTPResponse(status: 0) }
        var headers: [String: String] = [:]
        for (name, value) in http.allHeaderFields {
            if let name = name as? String, let value = value as? String { headers[name.lowercased()] = value }
        }
        return RemoteHTTPResponse(status: http.statusCode, headers: headers)
    }
}
