#if os(macOS)
import Foundation
import Testing
@testable import TUFFAppCore

@Suite struct SandboxTextTests {
    @Test func newlinesTabsAndRunsOfSpacesCollapseToOneSpace() {
        #expect(SandboxText.oneLine("a\nb") == "a b")
        #expect(SandboxText.oneLine("a\r\nb") == "a b")
        #expect(SandboxText.oneLine("a\n\n\nb") == "a b")
        #expect(SandboxText.oneLine("a\t\tb") == "a b")
        #expect(SandboxText.oneLine("a     b") == "a b")
    }

    @Test func controlFormatAndSeparatorCharactersBecomeSpaces() {
        #expect(SandboxText.oneLine("a\u{0007}b") == "a b")
        #expect(SandboxText.oneLine("a\u{0000}b") == "a b")
        #expect(SandboxText.oneLine("a\u{001B}b") == "a b")
        #expect(SandboxText.oneLine("a\u{200B}b") == "a b")
        #expect(SandboxText.oneLine("a\u{2028}b") == "a b")
        #expect(SandboxText.oneLine("a\u{2029}b") == "a b")
        #expect(SandboxText.oneLine("a\u{00A0}b") == "a b")
    }

    @Test func resultIsNeverMultiLine() {
        let nasty = "one\ntwo\rthree\u{2028}four\u{0085}five\u{000B}six\u{000C}seven"
        let cleaned = SandboxText.oneLine(nasty)
        #expect(cleaned.rangeOfCharacter(from: .newlines) == nil)
        #expect(cleaned == "one two three four five six seven")
    }

    @Test func textLongerThanTheLimitIsCutAndMarked() {
        let long = String(repeating: "a", count: 10)
        #expect(SandboxText.oneLine(long, limit: 5) == "aaaaa\u{2026}")
    }
}

@Suite struct SandboxProcessResultTests {
    @Test func tailKeepsTheLastFourLinesByDefault() {
        let result = SandboxProcessResult(status: 1, output: "a\nb\nc\nd\ne\nf\n")
        #expect(result.tail() == "c | d | e | f")
    }

    @Test func tailSkipsEmptyAndBlankLines() {
        let result = SandboxProcessResult(status: 1, output: "a\n\n   \n\t\nb\n\n")
        #expect(result.tail() == "a | b")
    }
}

@Suite struct SandboxErrorTests {
    static let everyCase: [SandboxError] = [
        .unsupportedSystem,
        .containerNotInstalled,
        .containerNotTrusted,
        .containerTooOld(found: "1.4.0", minimum: "1.5.0"),
        .containerNotSigned("code object is not signed"),
        .containerNotSigned(""),
        .containerCommandFailed(action: "start the sandbox", detail: "boom"),
        .containerCommandFailed(action: "start the sandbox", detail: ""),
        .timedOut(action: "start the sandbox"),
        .imageNotPublished,
        .digestMismatch(expected: "sha256:aa", found: "sha256:bb"),
        .digestMismatch(expected: "sha256:aa", found: nil),
        .anotherInstanceRunning,
        .unsafeMountPath,
        .noFreePort,
        .secretUnavailable("no keychain"),
        .tooManyAddresses,
        .hostAddressesUnknown,
        .notHealthy("no answer"),
        .protectionNotVerified("rules missing"),
        .stoppedWhileStarting,
        .notReady,
        .stillStarting,
        .noFoldersToMount,
        .folderAccessDenied,
        .unmountableFolder,
    ]

    @Test func everyCaseHasANonEmptySingleLineDescription() {
        for error in Self.everyCase {
            let text = error.description
            #expect(!text.isEmpty, "\(error)")
            #expect(text.rangeOfCharacter(from: .newlines) == nil, "\(error)")
            #expect(text == text.trimmingCharacters(in: .whitespaces), "\(error)")
        }
    }

    @Test func descriptionsAreDistinctAcrossKindsOfError() {
        let descriptions = Set(Self.everyCase.map(\.description))
        // Two cases appear twice with different payloads, so nothing collapses.
        #expect(descriptions.count == Self.everyCase.count)
    }
}

/// Runs real, harmless programs from /bin and /usr/bin.
@Suite struct FoundationSandboxProcessRunnerTests {
    let runner = FoundationSandboxProcessRunner()

    // MARK: run

    @Test func capturesStandardOutput() async throws {
        let result = try await runner.run(executable: "/bin/echo", arguments: ["hello", "sandbox"], timeout: 30)
        #expect(result.status == 0)
        #expect(result.output == "hello sandbox\n")
        #expect(result.timedOut == false)
    }

    @Test func reportsTheExactExitStatus() async throws {
        let result = try await runner.run(executable: "/bin/sh", arguments: ["-c", "exit 7"], timeout: 30)
        #expect(result.status == 7)
        #expect(result.output == "")
    }

    @Test func standardErrorIsMergedIntoTheOutput() async throws {
        let result = try await runner.run(
            executable: "/bin/sh", arguments: ["-c", "echo out; echo err 1>&2"], timeout: 30)
        #expect(result.status == 0)
        #expect(result.output.contains("out"))
        #expect(result.output.contains("err"))
    }

    @Test func aCommandThatCannotStartThrows() async {
        await #expect(throws: (any Error).self) {
            _ = try await runner.run(
                executable: "/nonexistent/tuff-sandbox-test-binary", arguments: [], timeout: 5)
        }
    }

    @Test func aCommandStillRunningAtTheTimeLimitIsEnded() async throws {
        let clock = ContinuousClock()
        let start = clock.now
        let result = try await runner.run(executable: "/bin/sleep", arguments: ["30"], timeout: 1)
        let elapsed = start.duration(to: clock.now)
        #expect(result.timedOut)
        #expect(result.status != 0)
        #expect(elapsed < .seconds(15))
    }

    @Test func outputIsCappedAtTheMaximum() async throws {
        #expect(FoundationSandboxProcessRunner.maximumOutputBytes == 1_048_576)
        // Two megabytes of NUL bytes; only the first megabyte is kept.
        let result = try await runner.run(
            executable: "/bin/sh",
            arguments: ["-c", "/bin/dd if=/dev/zero bs=1024 count=2048 2>/dev/null"],
            timeout: 60)
        #expect(result.status == 0)
        #expect(result.output.utf8.count == FoundationSandboxProcessRunner.maximumOutputBytes)
    }

    // MARK: environment

    @Test func aVariableOfTheTestProcessIsNotPassedOn() async throws {
        let name = "TUFF_SANDBOX_TEST_LEAK_" + UUID().uuidString.replacingOccurrences(of: "-", with: "")
        _ = setenv(name, "leaked-value", 1)
        defer { _ = unsetenv(name) }

        #expect(FoundationSandboxProcessRunner.environment[name] == nil)

        let result = try await runner.run(executable: "/usr/bin/env", arguments: [], timeout: 30)
        #expect(result.status == 0)
        #expect(!result.output.contains(name))
        #expect(!result.output.contains("leaked-value"))
        let lines = result.output.split(whereSeparator: \.isNewline).map(String.init)
        #expect(lines.contains("PATH=/usr/bin:/bin:/usr/sbin:/sbin"))
        #expect(lines.contains("LANG=C"))
    }

    @Test func theBlockingRunnerAlsoUsesTheFixedEnvironment() {
        let name = "TUFF_SANDBOX_TEST_LEAK_" + UUID().uuidString.replacingOccurrences(of: "-", with: "")
        _ = setenv(name, "leaked-value", 1)
        defer { _ = unsetenv(name) }

        let result = runner.runBlocking(executable: "/usr/bin/env", arguments: [], timeout: 30)
        #expect(result?.status == 0)
        #expect(result?.output.contains(name) == false)
        #expect(result?.output.contains("PATH=/usr/bin:/bin:/usr/sbin:/sbin") == true)
    }

    // MARK: runBlocking

    @Test func blockingRunReturnsNilWhenTheCommandOutlastsTheTimeout() {
        let clock = ContinuousClock()
        let start = clock.now
        let result = runner.runBlocking(executable: "/bin/sleep", arguments: ["30"], timeout: 1)
        let elapsed = start.duration(to: clock.now)
        #expect(result == nil)
        #expect(elapsed < .seconds(15))
    }

    @Test func blockingRunReturnsNilWhenTheCommandCannotStart() {
        let result = runner.runBlocking(
            executable: "/nonexistent/tuff-sandbox-test-binary", arguments: [], timeout: 5)
        #expect(result == nil)
    }
}
#endif
