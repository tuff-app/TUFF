import Foundation
import Synchronization
import TUFFRepackCore
@testable import TUFFAppCore

/// Stands in for the head installer so no test downloads a real head. The
/// default reports no head, which keeps the installer out of every test that
/// does not ask for it.
final class MockMTPHeadInstallerClient: AppMTPHeadInstallerClient, Sendable {
    private let state: Mutex<MTPHeadInstallStatus>
    private let failure: Mutex<Error?>
    private let targets = Mutex<[URL]>([])
    private let cancels = Mutex(0)
    private let active = Mutex<Task<Void, Never>?>(nil)
    let events: [AppModelInstallEvent]
    /// Waits for cancel before finishing, to test cancellation.
    let holdOpen: Bool

    init(status: MTPHeadInstallStatus = .unavailable, failure: Error? = nil,
         events: [AppModelInstallEvent] = [.downloadingMetadata], holdOpen: Bool = false) {
        state = Mutex(status)
        self.failure = Mutex(failure)
        self.events = events
        self.holdOpen = holdOpen
    }

    var installedModelDirectories: [URL] { targets.withLock { $0 } }
    var cancelCount: Int { cancels.withLock { $0 } }

    func setFailure(_ error: Error?) { failure.withLock { $0 = error } }

    func status(descriptor: AppModelInstallDescriptor, modelDirectory: URL) -> MTPHeadInstallStatus {
        state.withLock { $0 }
    }

    func install(descriptor: AppModelInstallDescriptor,
                 modelDirectory: URL) -> AsyncThrowingStream<AppModelInstallEvent, Error> {
        targets.withLock { $0.append(modelDirectory) }
        let events = events, holdOpen = holdOpen
        let failure = failure.withLock { $0 }
        return AsyncThrowingStream { continuation in
            let task = Task {
                for event in events { continuation.yield(event) }
                if holdOpen {
                    while !Task.isCancelled { try? await Task.sleep(nanoseconds: 1_000_000) }
                    self.state.withLock { $0 = .partial }
                    continuation.finish(throwing: CancellationError())
                    return
                }
                if let failure {
                    self.state.withLock { $0 = .partial }
                    continuation.finish(throwing: failure)
                    return
                }
                self.state.withLock { $0 = .installed }
                continuation.yield(.installed(modelDirectory))
                continuation.finish()
            }
            self.active.withLock { $0 = task }
            continuation.onTermination = { _ in task.cancel() }
        }
    }

    func cancel() { cancels.withLock { $0 += 1 } }

    func waitUntilStopped() async { await active.withLock { $0 }?.value }

    func remove(modelDirectory: URL) async throws {
        if let failure = failure.withLock({ $0 }) { throw failure }
        state.withLock { $0 = .missing }
    }
}
