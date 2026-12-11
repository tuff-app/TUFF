import Foundation

/// Tests that need something outside the repository (an installed model, a
/// real container, the network, a built executable) are switched on by
/// environment variables that a lane of `Scripts/test.sh` sets. Use these
/// with `.enabled(if:)` so such a test shows as skipped until its lane runs.
/// A test must never return early and count as passed.

/// True when every named variable is set to a non-empty value.
public func laneProvides(_ names: String...) -> Bool {
    let environment = ProcessInfo.processInfo.environment
    return names.allSatisfy { !(environment[$0] ?? "").isEmpty }
}

/// True when the named variable is exactly "1".
public func laneSwitch(_ name: String) -> Bool {
    ProcessInfo.processInfo.environment[name] == "1"
}
