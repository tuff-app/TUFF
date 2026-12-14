import Testing
@testable import TUFFAppCore

@Suite struct DecodeServiceLaunchPolicyTests {
    @Test func kickstartTargetsGUIJobWithoutRestartingIt() {
        let arguments = DecodeServiceInferenceClient.kickstartArguments(
            uid: 501, label: "com.tuff.decode.test")

        #expect(arguments == [
            "kickstart", "gui/501/com.tuff.decode.test",
        ])
        #expect(!arguments.contains("-k"))
    }

    @Test func socketFailureRemainsThePrimaryDiagnostic() {
        let message = DecodeServiceInferenceClient.socketFailureMessage(
            socketError: "No such file or directory", kickstartError: nil)

        #expect(message ==
            "decode service socket did not become ready: No such file or directory")

        // The kickstart diagnostic follows it when there is one.
        let withKickstart = DecodeServiceInferenceClient.socketFailureMessage(
            socketError: "No such file or directory",
            kickstartError: "Operation not permitted")

        #expect(withKickstart ==
            "decode service socket did not become ready: No such file or directory; launchctl kickstart failed: Operation not permitted")
    }
}

@Suite struct DecodeServiceSocketRetryTests {
    @Test func retriesStartFastThenSettleAtTenMilliseconds() {
        let delays = (0..<8).map { DecodeServiceInferenceClient.socketRetryDelay(afterAttempt: $0) }
        #expect(delays == [1_000, 1_000, 2_000, 2_000, 5_000, 10_000, 10_000, 10_000])
    }

    @Test func theRunAtLoadProbeIsShortAndTheFullWaitsAreUnchanged() {
        #expect(DecodeServiceInferenceClient.launchdProbeSeconds <= 0.06)
        #expect(DecodeServiceInferenceClient.launchdSocketTimeoutSeconds >= 1)
        #expect(DecodeServiceInferenceClient.directSocketTimeoutSeconds >= 2)
    }
}
