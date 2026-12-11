import Foundation
import Observation
import TUFFRepackCore

/// One model's install: its own directory, installer client, progress, and
/// cancellation.
///
/// Each catalog entry owns a coordinator, so downloads are independent of both
/// each other and of which model is currently selected for loading. Starting a
/// Qwen download does not disturb a Gemma download already in flight, and
/// neither one has to be the selected model to run.
@MainActor
@Observable
public final class ModelInstallCoordinator: Identifiable {
    public let descriptor: AppModelInstallDescriptor

    /// Where this model installs. Mutable because the user can point the
    /// selected model at a directory of their own.
    public private(set) var directoryURL: URL

    public private(set) var state: AppModelInstallState = .idle
    public private(set) var readiness: AppModelInstallReadiness = .checking
    public private(set) var installationStatus: AppModelInstallationStatus
    public private(set) var etaText: String?

    /// Called on the main actor when an install completes, so the owner can
    /// react (clear a stale load, select the freshly installed model).
    public var onInstalled: ((ModelInstallCoordinator) -> Void)?

    /// Bytes that other in-flight installs still have to write.
    ///
    /// A coordinator cannot see its siblings, but free space is shared: without
    /// this, two models each ask "is there room for me?", both get yes on a disk
    /// that fits only one, and the loser fails deep into a multi-gigabyte
    /// transfer. The owner supplies the running total.
    public var reservedByOtherInstalls: () -> UInt64 = { 0 }

    /// Bytes this install still has to write, for sizing another model's
    /// free-space check while this one runs.
    ///
    /// During payload copy the installer reports exact totals; before that the
    /// pessimistic estimate is the whole installed size.
    public var outstandingBytes: UInt64 {
        guard isInstalling else { return 0 }
        if case .copyingPayload(let reused, let downloaded, let total) = state {
            let written = reused + downloaded
            return total > written ? total - written : 0
        }
        return descriptor.installedBytes
    }

    public nonisolated var id: String { descriptor.id }

    private let client: any AppModelInstallerClient
    private var task: Task<Void, Never>?
    private var generation: UInt64 = 0
    private var etaEstimator = DownloadETAEstimator()
    private let etaClock: SuspendingClock
    private let etaOrigin: SuspendingClock.Instant

    public init(descriptor: AppModelInstallDescriptor,
                directoryURL: URL,
                client: any AppModelInstallerClient) {
        let directory = directoryURL.standardizedFileURL
        self.descriptor = descriptor
        self.directoryURL = directory
        self.client = client
        // Probed against this coordinator's own descriptor: a catalog entry is
        // responsible for one model, so a directory holding a different
        // supported model is a mismatch to report, not an install to adopt.
        self.installationStatus = AppModelInstallationProbe.status(
            at: directory, descriptor: descriptor)
        let clock = SuspendingClock()
        self.etaClock = clock
        self.etaOrigin = clock.now
        refreshReadiness()
    }

    /// A coordinator for a catalog entry installing to its default location.
    public static func shipped(_ descriptor: AppModelInstallDescriptor)
        -> ModelInstallCoordinator {
        ModelInstallCoordinator(
            descriptor: descriptor,
            directoryURL: AppModelLocation.defaultURL(descriptor: descriptor),
            client: RepackModelInstallerClient(descriptor: descriptor))
    }

    // MARK: - Derived state

    public var isInstalled: Bool { installationStatus == .complete }

    public var isInstalling: Bool { state.isInstalling }

    public var requirement: AppModelInstallRequirement? { readiness.requirement }

    public var canInstall: Bool {
        guard case .ready = readiness else { return false }
        return !isInstalling && !isInstalled
    }

    public var canCancel: Bool { state.canCancel && task != nil }

    public var hasPartialDownload: Bool {
        guard let paths = try? RemoteInstallPaths(outputDirectory: directoryURL.path) else {
            return false
        }
        return FileManager.default.fileExists(atPath: paths.partialDirectory)
            || FileManager.default.fileExists(atPath: paths.checkpointFile)
    }

    public var canDiscard: Bool { hasPartialDownload && !isInstalling }

    /// Entries occupying the destination that the installer will not write over,
    /// such as a symlink standing where the model directory belongs. While these
    /// exist every download attempt fails the same way, so the UI offers to clear
    /// them instead of leaving the model stuck.
    public var blockedInstallEntries: [String] {
        guard !isInstalled else { return [] }
        return client.blockedInstallEntries(outputDirectory: directoryURL)
    }

    public var isInstallPathBlocked: Bool { !blockedInstallEntries.isEmpty }

    public var canClearInstallPath: Bool { isInstallPathBlocked && !isInstalling }

    // MARK: - Commands

    /// Point this model at a different directory, abandoning any install in
    /// flight against the old one.
    public func setDirectory(_ url: URL) {
        let directory = url.standardizedFileURL
        guard directory != directoryURL else { return }
        cancelInFlight()
        directoryURL = directory
        state = .idle
        refresh()
    }

    public func install() {
        refreshReadiness()
        guard canInstall else { return }
        cancelInFlight()
        resetETA()
        generation &+= 1
        let generation = self.generation
        let outputDirectory = directoryURL
        state = .checking
        // Construct the stream before exposing the consumer task. Its builder
        // registers the installer's worker synchronously, so an immediate
        // Cancel cannot arrive in the gap between `.checking` and registration.
        let stream = client.installDefaultModel(outputDirectory: outputDirectory)
        task = Task { [weak self] in
            do {
                for try await event in stream {
                    guard let self else { return }
                    self.apply(event, generation: generation)
                }
                self?.finishStream(generation: generation)
            } catch is CancellationError {
                self?.finishCancellation(generation: generation)
            } catch {
                self?.finishFailure(error, generation: generation)
            }
        }
    }

    public func cancel() {
        guard canCancel else { return }
        state = .cancelling
        client.cancel()
    }

    /// Remove the blocking entries and re-probe, so the next Download starts from
    /// a clean destination. Removing a symlink never touches its target.
    public func clearBlockedInstallPath() {
        guard canClearInstallPath else { return }
        cancelInFlight()
        generation &+= 1
        let generation = self.generation
        let outputDirectory = directoryURL
        state = .discarding
        task = Task { [weak self, client] in
            do {
                try await client.clearBlockedInstallPath(outputDirectory: outputDirectory)
                guard let self, generation == self.generation else { return }
                self.task = nil
                self.state = .idle
                self.refresh()
            } catch {
                self?.finishFailure(error, generation: generation)
            }
        }
    }

    /// Only a finished catalog install can be deleted. Custom checkpoints are
    /// the user's own folders and are removed through their own path.
    public var canDeleteInstalled: Bool {
        isInstalled && !isInstalling && descriptor.customIdentity == nil
    }

    /// Delete the downloaded model folder and re-probe, so the row returns to
    /// "Download". Throws if the folder cannot be removed.
    public func deleteInstalled() async throws {
        guard canDeleteInstalled else { return }
        cancelInFlight()
        generation &+= 1
        let outputDirectory = directoryURL
        try await client.removeInstalledModel(outputDirectory: outputDirectory)
        refresh()
    }

    public func discard() {
        guard canDiscard else { return }
        cancelInFlight()
        generation &+= 1
        let generation = self.generation
        let outputDirectory = directoryURL
        state = .discarding
        task = Task { [weak self, client] in
            do {
                try await client.discardPartialInstall(outputDirectory: outputDirectory)
                guard let self, generation == self.generation else { return }
                self.task = nil
                self.state = .idle
                self.refresh()
            } catch {
                self?.finishFailure(error, generation: generation)
            }
        }
    }

    /// Re-probe the directory and recompute free-space readiness.
    public func refresh() {
        installationStatus = AppModelInstallationProbe.status(
            at: directoryURL, descriptor: descriptor)
        refreshReadiness()
    }

    // MARK: - Internals

    private func refreshReadiness() {
        guard !isInstalled else { return }
        // Measuring the requirement takes the install lock. While this model is
        // downloading, its own installer already holds that lock, so probing
        // would report the download as a conflict with itself. The requirement
        // cannot change mid-run anyway, so keep what was measured before it
        // started.
        guard !isInstalling else { return }
        readiness = .checking
        do {
            let measured = try client.checkInstallRequirement(
                outputDirectory: directoryURL)
            // The installer measures the whole disk. Anything another running
            // install still owes is already spoken for, so it is not available
            // to this one.
            let reserved = reservedByOtherInstalls()
            let requirement = AppModelInstallRequirement(
                probePath: measured.probePath,
                requiredBytes: measured.requiredBytes,
                availableBytes: measured.availableBytes > reserved
                    ? measured.availableBytes - reserved
                    : 0)
            readiness = requirement.canInstall
                ? .ready(requirement)
                : .insufficientSpace(requirement)
        } catch let error as RepackError {
            // A lock held by another install is a transient condition, not a
            // property of this model. Reporting it as a readiness failure put a
            // red error under a healthy progress bar.
            if case .installBusy = error {
                readiness = .checking
            } else {
                readiness = .failed("\(error)")
            }
        } catch {
            readiness = .failed("\(error)")
        }
    }

    private func cancelInFlight() {
        generation &+= 1
        task?.cancel()
        client.cancel()
        task = nil
    }

    private func apply(_ event: AppModelInstallEvent, generation: UInt64) {
        guard generation == self.generation else { return }
        switch event {
        case .checking:
            resetETA()
            state = .checking
        case .downloadingMetadata:
            resetETA()
            state = .downloadingMetadata
        case .planning:
            resetETA()
            state = .planning
        case .reservingOutput:
            resetETA()
            state = .reservingOutput
        case .copyingPayload(let reused, let downloadedThisRun, let total):
            state = .copyingPayload(
                reusedBytes: reused,
                downloadedThisRunBytes: downloadedThisRun,
                totalBytes: total)
            updateETA(
                reusedBytes: reused,
                downloadedThisRunBytes: downloadedThisRun,
                totalBytes: total)
        case .hashingOutput(let file):
            resetETA()
            state = .hashingOutput(file)
        case .finalizing:
            resetETA()
            state = .finalizing
        case .readyToActivate:
            finishFailure(
                RepackError.configurationInvalid(
                    detail: "text installer returned a vision-only activation event"),
                generation: generation)
        case .installed(let url):
            resetETA()
            let directory = url.standardizedFileURL
            directoryURL = directory
            installationStatus = AppModelInstallationProbe.status(
                at: directory, descriptor: descriptor)
            guard installationStatus == .complete else {
                // Say what failed. The probe knows exactly which check did not
                // hold, and throwing that away left "did not pass metadata
                // validation" as the only clue to a download that had in fact
                // completed correctly and was merely labelled with the wrong
                // variant.
                let reason: String
                if case .partial(let detail) = installationStatus {
                    reason = detail
                } else {
                    reason = "the installed files are incomplete"
                }
                finishFailure(
                    RepackError.configurationInvalid(
                        detail: "completed install did not pass metadata "
                            + "validation: \(reason)"),
                    generation: generation)
                return
            }
            state = .installed(modelDirectory: directory)
            task = nil
            onInstalled?(self)
        }
    }

    private func finishStream(generation: UInt64) {
        guard generation == self.generation, task != nil else { return }
        if state == .cancelling {
            finishCancellation(generation: generation)
        } else if !isInstalled {
            finishFailure(
                RepackError.configurationInvalid(
                    detail: "installer ended before completion"),
                generation: generation)
        }
    }

    private func finishCancellation(generation: UInt64) {
        guard generation == self.generation else { return }
        task = nil
        state = .cancelled
        resetETA()
        refresh()
    }

    private func finishFailure(_ error: Error, generation: UInt64) {
        guard generation == self.generation else { return }
        task = nil
        resetETA()
        // A saved partial download makes the failure resumable rather than
        // terminal, so the UI can offer Resume instead of only Download.
        let hasSavedDownload = hasPartialDownload
        state = hasSavedDownload ? .recoverable("\(error)") : .failed("\(error)")
        if let repackError = error as? RepackError,
           case .diskSpaceInsufficient(let path, let required, let available) = repackError {
            // Keep the installer's own measurement; re-probing would report
            // free space after the failed run released its reservation.
            readiness = .insufficientSpace(
                AppModelInstallRequirement(probePath: path,
                                           requiredBytes: required,
                                           availableBytes: available))
        } else {
            refresh()
            if hasSavedDownload { state = .recoverable("\(error)") }
        }
    }

    private func updateETA(reusedBytes: UInt64,
                           downloadedThisRunBytes: UInt64,
                           totalBytes: UInt64) {
        let observation = DownloadETAObservation(
            reusedBytes: reusedBytes,
            downloadedThisRunBytes: downloadedThisRunBytes,
            totalBytes: totalBytes)
        setETA(etaEstimator.update(observation, timestamp: etaTimestamp))
    }

    private var etaTimestamp: Double {
        let components = etaOrigin.duration(to: etaClock.now).components
        return Double(components.seconds)
            + Double(components.attoseconds) / 1_000_000_000_000_000_000
    }

    private func resetETA() {
        etaEstimator.reset()
        etaText = nil
    }

    private func setETA(_ presentation: DownloadETAPresentation) {
        etaText = DownloadETAFormatter.string(for: presentation)
    }
}
