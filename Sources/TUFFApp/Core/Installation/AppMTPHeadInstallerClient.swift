import Foundation
import Synchronization
import TUFFModelCatalog
import TUFFRepackCore

/// Installs a model's multi-token prediction head into `<model>.mtp` beside
/// its folder. The head is an add-on, like image support: it is downloaded
/// only when the person asks for it on the model's card, and can be removed
/// there. Deleting the model removes it too.
public protocol AppMTPHeadInstallerClient: Sendable {
    func status(descriptor: AppModelInstallDescriptor, modelDirectory: URL) -> MTPHeadInstallStatus
    func install(descriptor: AppModelInstallDescriptor,
                 modelDirectory: URL) -> AsyncThrowingStream<AppModelInstallEvent, Error>
    func cancel()
    /// Returns once the last install has stopped and let go of the folder.
    /// The stream can end before that when its reader is cancelled.
    func waitUntilStopped() async
    /// Removes the head and any saved partial download.
    func remove(modelDirectory: URL) async throws
}

public extension AppModelInstallDescriptor {
    /// The catalog's pinned head for this model, if it has one.
    var mtpHeadSource: TUFFMTPHeadSource? {
        guard customIdentity == nil else { return nil }
        return catalogID.flatMap(TUFFModelCatalog.model(id:))?.mtpHead
    }
}

public final class RepackMTPHeadInstallerClient: AppMTPHeadInstallerClient {
    typealias Runner = @Sendable (TUFFMTPHeadSource, URL,
                                  @escaping @Sendable (ModelInstallProgress) -> Void) async throws -> URL

    private let runner: Runner
    private let active = Mutex<Task<Void, Never>?>(nil)

    public convenience init() {
        self.init(runner: { source, directory, progress in
            try await RepackMTPHeadInstallerClient.installHead(
                source: source, modelDirectory: directory, progress: progress)
        })
    }

    init(runner: @escaping Runner) { self.runner = runner }

    /// The installer the app and the model install share.
    static func installHead(source: TUFFMTPHeadSource, modelDirectory: URL,
                            progress: @escaping @Sendable (ModelInstallProgress) -> Void) async throws -> URL {
        try await MTPHeadInstaller(options: MTPHeadInstallOptions(
            source: source, textModelDirectory: modelDirectory,
            token: ProcessInfo.processInfo.environment["HF_TOKEN"])).run(progress: progress)
    }

    public func status(descriptor: AppModelInstallDescriptor, modelDirectory: URL) -> MTPHeadInstallStatus {
        MTPHeadInstaller.status(textModelDirectory: modelDirectory, source: descriptor.mtpHeadSource)
    }

    public func install(descriptor: AppModelInstallDescriptor,
                        modelDirectory: URL) -> AsyncThrowingStream<AppModelInstallEvent, Error> {
        AsyncThrowingStream { continuation in
            guard let source = descriptor.mtpHeadSource else {
                continuation.finish(throwing: RepackError.configurationInvalid(
                    detail: "\(descriptor.displayName) has no multi-token prediction head"))
                return
            }
            let runner = self.runner
            let task = Task {
                do {
                    continuation.yield(.checking)
                    let directory = try await runner(source, modelDirectory.standardizedFileURL) { progress in
                        continuation.yield(RepackModelInstallerClient.event(for: progress))
                    }
                    try Task.checkCancellation()
                    continuation.yield(.installed(directory))
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            active.withLock { $0?.cancel(); $0 = task }
            continuation.onTermination = { _ in task.cancel() }
        }
    }

    public func cancel() {
        active.withLock { $0?.cancel() }
    }

    public func waitUntilStopped() async {
        await active.withLock { $0 }?.value
    }

    public func remove(modelDirectory: URL) async throws {
        let directory = modelDirectory.standardizedFileURL
        try await Task.detached {
            try MTPHeadInstaller.removeInstalled(textModelDirectory: directory)
        }.value
    }
}
