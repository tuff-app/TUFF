import Foundation

/// The wording behind the app's memory figure, in one place so the HUD popover,
/// the HUD tooltip and the inspector rows cannot drift apart.
///
/// The figure is everything the model has in RAM: the inference process's
/// `phys_footprint` plus the model's files in the file cache. The footprint
/// alone left the weights out (a 31 GB model running from RAM read under
/// 1 GB), because macOS lists mapped and cached file pages under Cached Files
/// and charges them to no process.
@MainActor
public enum MemoryFootprintExplanation {
    /// The live figure, split into its two parts.
    public static func text(chargedBytes: UInt64?, modelFileBytes: UInt64?) -> String {
        let charged = chargedBytes.map {
            "\(MetricFormat.memory($0)) is charged to TUFF itself: "
                + "the KV cache, working buffers and expert slots."
        } ?? "TUFF's own share, the KV cache, working buffers and expert slots, "
            + "is added once the model has answered."
        guard let modelFileBytes else {
            return [charged, "The model's weights in RAM are still being measured."]
                .joined(separator: "\n\n")
        }
        let total = (chargedBytes ?? 0) &+ modelFileBytes
        return [
            "\(MetricFormat.memory(total)) in RAM for the model.",
            "\(MetricFormat.memory(modelFileBytes)) is the model's weights and experts "
                + "in the file cache. Activity Monitor lists these under Cached Files, "
                + "and macOS can free them when another app needs the memory.",
            charged,
        ].joined(separator: "\n\n")
    }

    /// For rows that show only the charged part, such as the peak.
    public static let exclusionNote =
        "What macOS charged to TUFF itself: the KV cache, working buffers and "
        + "expert slots. The model's weights in the file cache are not in this "
        + "figure. The memory figure at the top of the chat includes them."
}
