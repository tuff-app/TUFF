#if os(macOS)
import Foundation
import Testing
@testable import TUFFAppCore

private func makeTool(_ world: FakeContainerWorld, installed: Bool = true,
                      team: String? = nil) -> ContainerTool {
    ContainerTool(runner: world, path: FakeContainerWorld.containerPath,
                  isExecutable: { _ in installed }, fileExists: { _ in installed },
                  requiredTeamIdentifier: team)
}

/// The `SandboxError` a call throws, or nil when it does not throw.
private func thrownError(_ body: () async throws -> Void) async -> SandboxError? {
    do {
        try await body()
    } catch let error as SandboxError {
        return error
    } catch {
        Issue.record("Unexpected error: \(error)")
    }
    return nil
}

private func commandNames(_ world: FakeContainerWorld) -> [String] {
    world.calls.map { FakeContainerWorld.name(of: $0) }
}

/// A runner whose `run` always throws and whose `runBlocking` never answers.
private struct ThrowingRunner: SandboxProcessRunning {
    struct Failure: LocalizedError {
        var errorDescription: String? { "disk\nexploded" }
    }

    func run(executable: String, arguments: [String],
             timeout: TimeInterval) async throws -> SandboxProcessResult {
        throw Failure()
    }

    func runBlocking(executable: String, arguments: [String],
                     timeout: TimeInterval) -> SandboxProcessResult? {
        nil
    }
}

@Suite struct ContainerVersionTests {
    @Test func parsesTheRealVersionOutput() {
        let version = ContainerVersion.parse("container CLI version 1.5.0 (build: release, commit: d265d66)")
        #expect(version == ContainerVersion(major: 1, minor: 5, patch: 0))
    }

    @Test func garbageGivesNil() {
        #expect(ContainerVersion.parse("") == nil)
        #expect(ContainerVersion.parse("no digits here") == nil)
        #expect(ContainerVersion.parse("v1") == nil)
        #expect(ContainerVersion.parse("1.") == nil)
        #expect(ContainerVersion.parse(".5") == nil)
        #expect(ContainerVersion.parse("a.b.c") == nil)
    }

    @Test func aNumberTooBigForAnIntGivesNil() {
        #expect(ContainerVersion.parse("99999999999999999999.1.0") == nil)
    }

    @Test func versionsAreOrderedNumerically() {
        let v149 = ContainerVersion(major: 1, minor: 4, patch: 9)
        let v150 = ContainerVersion(major: 1, minor: 5, patch: 0)
        let v151 = ContainerVersion(major: 1, minor: 5, patch: 1)
        let v1100 = ContainerVersion(major: 1, minor: 10, patch: 0)
        let v200 = ContainerVersion(major: 2, minor: 0, patch: 0)
        #expect(v149 < v150)
        #expect(v150 < v151)
        #expect(v151 < v1100)
        #expect(v1100 < v200)
        #expect(!(v150 < v150))
        #expect(v150 >= v150)
        #expect(v200 > v1100)
        #expect([v200, v149, v1100, v150, v151].sorted() == [v149, v150, v151, v1100, v200])
    }
}

@Suite struct ContainerToolVerifyTests {
    @Test func checksTheSignatureBeforeRunningTheTool() async throws {
        let world = FakeContainerWorld()
        _ = try await makeTool(world).verify()
        #expect(world.calls == [
            FakeContainerWorld.Call(
                executable: "/usr/bin/codesign",
                arguments: ["--verify", "--strict", FakeContainerWorld.containerPath]),
            FakeContainerWorld.Call(
                executable: "/usr/bin/codesign",
                arguments: ["-dv", "--verbose=2", FakeContainerWorld.containerPath]),
            FakeContainerWorld.Call(
                executable: FakeContainerWorld.containerPath, arguments: ["--version"]),
        ])
        #expect(commandNames(world) == ["codesign", "codesign", "version"])
    }

    @Test func aToolThatIsThereButNotTrustedIsNotCalledNotInstalled() async {
        let world = FakeContainerWorld()
        let tool = ContainerTool(runner: world, path: FakeContainerWorld.containerPath,
                                 isExecutable: { _ in false }, fileExists: { _ in true })
        let error = await thrownError { _ = try await tool.verify() }
        #expect(error == SandboxError.containerNotTrusted)
        #expect(world.calls.isEmpty)
    }

    @Test func aFailedSignatureCheckThrowsNotSignedAndNeverRunsTheTool() async {
        let world = FakeContainerWorld()
        world.codesignStatus = 1
        let error = await thrownError { _ = try await makeTool(world).verify() }
        #expect(error == SandboxError.containerNotSigned("code object is not signed at all"))
        #expect(world.count("version") == 0)
        #expect(commandNames(world) == ["codesign"])
    }

    @Test func aTimedOutSignatureCheckThrowsNotSigned() async {
        let world = FakeContainerWorld()
        world.failures["codesign"] = SandboxProcessResult(status: 0, output: "", timedOut: true)
        let error = await thrownError { _ = try await makeTool(world).verify() }
        #expect(error == SandboxError.containerNotSigned(""))
        #expect(world.count("version") == 0)
    }

    @Test func aMatchingTeamIdentifierPasses() async throws {
        let world = FakeContainerWorld()
        let version = try await makeTool(world, team: "TESTTEAM01").verify()
        #expect(version == ContainerVersion(major: 1, minor: 5, patch: 0))
    }

    @Test func aPinnedTeamIsAlsoRequiredFromTheSignatureCheckItself() async throws {
        let world = FakeContainerWorld()
        _ = try await makeTool(world, team: "TESTTEAM01").verify()
        let arguments = world.calls[0].arguments
        #expect(arguments.first == "--verify")
        #expect(arguments.contains("-R=anchor apple generic and certificate leaf[subject.OU] = \"TESTTEAM01\""))
        #expect(arguments.last == FakeContainerWorld.containerPath)
    }

    @Test func theAppPinsTheTeamOfAppleContainerSignature() {
        #expect(ContainerTool.appleTeamIdentifier == "UPBK2H6LZM")
        #expect(SandboxDependencies.live().tool.requiredTeamIdentifier == "UPBK2H6LZM")
    }

    @Test func anAdHocSignatureIsRefused() async {
        let world = FakeContainerWorld()
        world.codesignDetails = "Identifier=container\nSignature=adhoc\nTeamIdentifier=not set\n"
        let error = await thrownError { _ = try await makeTool(world, team: nil).verify() }
        #expect(error == SandboxError.containerNotSigned("it is not signed by a developer"))
        #expect(world.count("version") == 0)
    }

    @Test func noTeamAtAllIsRefusedWithoutAPin() async {
        let world = FakeContainerWorld()
        world.codesignDetails = "Identifier=container\nTeamIdentifier=not set\n"
        let error = await thrownError { _ = try await makeTool(world, team: nil).verify() }
        #expect(error == SandboxError.containerNotSigned("it does not name a developer team"))
        #expect(world.count("version") == 0)
    }

    @Test func aFileOnlyRootCanChangeIsTrusted() {
        #expect(ContainerTool.isTrustedFile("/bin/ls"))
        #expect(!ContainerTool.isTrustedFile("/nonexistent/container"))
    }

    @Test func aFileThePersonOwnsIsNotTrusted() throws {
        guard getuid() != 0 else { return }
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("tuff-sandbox-fake-container-\(UUID().uuidString)")
        try "#!/bin/sh\n".write(to: url, atomically: true, encoding: .utf8)
        defer { try? FileManager.default.removeItem(at: url) }
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: url.path)
        #expect(!ContainerTool.isTrustedFile(url.path))
    }

    @Test func aDifferentTeamIdentifierIsRefused() async {
        let world = FakeContainerWorld()
        let error = await thrownError { _ = try await makeTool(world, team: "OTHERTEAM9").verify() }
        #expect(error == SandboxError.containerNotSigned("the signer is not the expected one"))
        #expect(world.count("version") == 0)
    }

    @Test func aTeamIdentifierThatOnlyStartsTheSameIsRefused() async {
        let world = FakeContainerWorld()
        let error = await thrownError { _ = try await makeTool(world, team: "TESTTEAM").verify() }
        #expect(error == SandboxError.containerNotSigned("the signer is not the expected one"))
    }

    @Test func aMissingTeamLineIsRefused() async {
        let world = FakeContainerWorld()
        world.codesignDetails = "Identifier=com.apple.container\n"
        let error = await thrownError { _ = try await makeTool(world, team: "TESTTEAM01").verify() }
        #expect(error == SandboxError.containerNotSigned("the signer is not the expected one"))
    }

    @Test func aTooOldVersionIsRefused() async {
        let world = FakeContainerWorld()
        world.versionOutput = "container CLI version 1.4.2 (build: release)"
        let error = await thrownError { _ = try await makeTool(world).verify() }
        #expect(error == SandboxError.containerTooOld(found: "1.4.2", minimum: "1.5.0"))
    }

    @Test func anUnparseableVersionThrowsCommandFailed() async {
        let world = FakeContainerWorld()
        world.versionOutput = "garbage"
        let error = await thrownError { _ = try await makeTool(world).verify() }
        #expect(error == SandboxError.containerCommandFailed(
            action: "read the version of the container tool", detail: "garbage"))
    }
}

@Suite struct ContainerToolCommandTests {
    // MARK: system

    @Test func systemIsNotRunningWhenStatusTimesOut() async {
        let world = FakeContainerWorld()
        world.failures["system status"] = SandboxProcessResult(status: 0, output: "", timedOut: true)
        let running = await makeTool(world).systemIsRunning()
        #expect(running == false)
    }

    @Test func startSystemFailureIsCommandFailed() async {
        let world = FakeContainerWorld()
        world.failures["system start"] = SandboxProcessResult(status: 1, output: "kernel download failed\n")
        let error = await thrownError { try await makeTool(world).startSystem() }
        #expect(error == SandboxError.containerCommandFailed(
            action: "start Apple container's system service", detail: "kernel download failed"))
    }

    @Test func aTimeoutIsReportedEvenWhenTheStatusIsNonZero() async {
        let world = FakeContainerWorld()
        world.failures["system start"] = SandboxProcessResult(status: 15, output: "killed\n", timedOut: true)
        let error = await thrownError { try await makeTool(world).startSystem() }
        #expect(error == SandboxError.timedOut(action: "start Apple container's system service"))
    }

    @Test func aThrowingRunnerBecomesCommandFailedWithACleanedMessage() async {
        let tool = ContainerTool(runner: ThrowingRunner(), path: FakeContainerWorld.containerPath,
                                 isExecutable: { _ in true })
        let error = await thrownError { try await tool.startSystem() }
        #expect(error == SandboxError.containerCommandFailed(
            action: "start Apple container's system service", detail: "disk exploded"))
    }

    // MARK: list

    @Test func containerIDsInSkipsTheHeader() {
        let output = "ID  IMAGE  OS  ARCH  STATE  ADDR\nalpha  img  linux  arm64  running  192.168.64.2\nbeta  img  linux  arm64  stopped\n"
        #expect(ContainerTool.containerIDs(in: output) == ["alpha", "beta"])
    }

    @Test func listPassesAllWhenAskedForStoppedContainersToo() async throws {
        let world = FakeContainerWorld()
        world.addContainer("run1", running: true)
        world.addContainer("old1", running: false)
        let ids = try await makeTool(world).containerIDs(all: true)
        #expect(ids == ["run1", "old1"])
        #expect(world.containerCalls == [["list", "--all", "--quiet"]])
    }

    // MARK: stop and delete

    @Test func stopAndDeleteStillDeletesWhenStopFails() async {
        let world = FakeContainerWorld()
        world.failures["stop"] = SandboxProcessResult(status: 1, output: "no such container\n")
        await makeTool(world).stopAndDelete("c1")
        #expect(world.containerCalls == [["stop", "c1"], ["delete", "c1"]])
    }

    @Test func blockingStopAndDeleteReturnsTrueWhenTheContainerIsGone() {
        let world = FakeContainerWorld()
        world.addContainer("c1", running: true)
        world.addContainer("other", running: true)
        let gone = makeTool(world).stopAndDeleteBlocking("c1")
        #expect(gone)
        #expect(world.containerCalls == [["stop", "c1"], ["delete", "c1"], ["list", "--all", "--quiet"]])
        #expect(world.runningContainers == ["other"])
    }

    @Test func blockingStopAndDeleteReturnsFalseWhenTheContainerStays() {
        let world = FakeContainerWorld()
        world.addContainer("stuck", running: true)
        world.undeletable = ["stuck"]
        #expect(makeTool(world).stopAndDeleteBlocking("stuck") == false)
    }

    @Test func blockingStopAndDeleteReturnsFalseWhenTheListFails() {
        let world = FakeContainerWorld()
        world.failures["list"] = SandboxProcessResult(status: 1, output: "service not running\n")
        #expect(makeTool(world).stopAndDeleteBlocking("c1") == false)
    }

    // MARK: exec

    @Test func execReturnsANonZeroStatusInsteadOfThrowing() async throws {
        let world = FakeContainerWorld()
        world.failures["exec echo"] = SandboxProcessResult(status: 3, output: "bad\n")
        let result = try await makeTool(world).exec("c1", ["echo", "hi"])
        #expect(result.status == 3)
        #expect(result.output == "bad\n")
        #expect(result.timedOut == false)
    }

    // MARK: images

    @Test func inspectImageIsNilWhenTheCommandTimesOut() async {
        let world = FakeContainerWorld()
        world.failures["image inspect"] = SandboxProcessResult(status: 0, output: "{}", timedOut: true)
        let output = await makeTool(world).inspectImage("registry.example/img")
        #expect(output == nil)
    }
}
#endif
