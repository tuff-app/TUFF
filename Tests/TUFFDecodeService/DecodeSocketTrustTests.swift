import Darwin
import Foundation
import Testing
import TUFFDecodeProtocol

/// The decode socket lives in a world-writable directory and carries model
/// paths, attachment paths and generated text. Only this user may connect.
@Suite struct DecodeSocketTrustTests {
    @Test func aConnectionFromThisUserIsAccepted() async throws {
        let path = "/private/tmp/tuff-trust-\(UUID().uuidString).sock"
        defer { unlink(path) }
        let accepted = Mutex2<(input: FileHandle, output: FileHandle)?>(nil)
        let listener = Thread {
            accepted.set(try? DecodeUnixSocket.listenAndAccept(path: path))
        }
        listener.start()
        let ready = Date().addingTimeInterval(5)
        while !FileManager.default.fileExists(atPath: path), Date() < ready {
            usleep(5_000)
        }

        // The socket file exists from bind(), which is before listen(), so a
        // connect in that window is refused. The production client retries for
        // the same reason.
        let client = try connectWithRetry(path: path)
        let deadline = Date().addingTimeInterval(5)
        while accepted.get() == nil, Date() < deadline { usleep(5_000) }
        #expect(accepted.get() != nil, "the owner's own connection was refused")
        try? client.input.close()
        try? client.output.close()
    }

    /// The socket is created before the app connects, so anyone can reach it in
    /// that window. It must not be readable by other users at all.
    @Test func theSocketIsNotReachableByOtherUsers() async throws {
        let path = "/private/tmp/tuff-mode-\(UUID().uuidString).sock"
        defer { unlink(path) }
        let listener = Thread {
            _ = try? DecodeUnixSocket.listenAndAccept(path: path)
        }
        listener.start()
        let ready = Date().addingTimeInterval(5)
        while !FileManager.default.fileExists(atPath: path), Date() < ready {
            usleep(5_000)
        }

        var info = stat()
        #expect(lstat(path, &info) == 0)
        let mode = info.st_mode & 0o777
        #expect(mode & 0o077 == 0,
                "the socket is reachable by other users: \(String(mode, radix: 8))")

        // Unblock the listener.
        let client = try? connectWithRetry(path: path)
        try? client?.input.close()
        try? client?.output.close()
    }
}

private func connectWithRetry(
    path: String,
    timeout: TimeInterval = 10
) throws -> (input: FileHandle, output: FileHandle) {
    let deadline = Date().addingTimeInterval(timeout)
    var lastError: Error?
    while Date() < deadline {
        do { return try DecodeUnixSocket.connect(path: path) }
        catch { lastError = error; usleep(5_000) }
    }
    throw lastError ?? POSIXError(.ECONNREFUSED)
}

/// A tiny lock, because `Synchronization.Mutex` cannot hold a non-Sendable
/// tuple of file handles.
private final class Mutex2<Value>: @unchecked Sendable {
    private let lock = NSLock()
    private var value: Value

    init(_ value: Value) { self.value = value }

    func get() -> Value {
        lock.lock(); defer { lock.unlock() }
        return value
    }

    func set(_ newValue: Value) {
        lock.lock(); defer { lock.unlock() }
        value = newValue
    }
}
