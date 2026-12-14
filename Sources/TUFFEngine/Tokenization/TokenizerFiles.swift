import Foundation
import Hub
import yyjson

/// Reads a local tokenizer folder into the same two `Config` trees that
/// `LanguageModelConfigurationFromHub(modelFolder:)` produces, in less time.
///
/// The library parses `tokenizer.json` with yyjson and then converts the whole
/// document to `Config` on one thread. For a 250,000-entry vocabulary and
/// 250,000 to 515,000 merges that conversion is most of the parse. Here the
/// large arrays and objects are converted in chunks across cores, and every
/// node is built with the same `Config` initializer the library uses, in the
/// same order, so the trees are identical.
///
/// Only the common local layout is handled: `tokenizer.json`, a
/// `tokenizer_config.json` that names its `tokenizer_class`, and optionally
/// `chat_template.jinja`. Anything else returns nil and the caller loads
/// through the library, which then gives the result or error it always gave.
/// The same happens on any read or parse failure, so a missing, unreadable or
/// corrupt file is rejected exactly as before.
///
/// `TUFF_FAST_TOKENIZER_LOAD=off` turns this off.
enum TokenizerFiles {
    struct Loaded: Sendable {
        let tokenizerConfig: Config
        let tokenizerData: Config
    }

    static func isEnabled(environment: [String: String] = ProcessInfo.processInfo.environment) -> Bool {
        switch environment["TUFF_FAST_TOKENIZER_LOAD"]?.lowercased() {
        case "off", "0", "false", "no": false
        default: true
        }
    }

    /// The tokenizer configs for `folder`, or nil when the library should load it.
    static func load(folder: URL, fileManager: FileManager = .default) -> Loaded? {
        func exists(_ name: String) -> Bool {
            fileManager.fileExists(atPath: folder.appendingPathComponent(name).path)
        }
        // A JSON chat template, or no tokenizer_config.json, goes through the
        // library's fallbacks, which are not reproduced here.
        guard exists("tokenizer.json"), exists("tokenizer_config.json"),
              !(exists("chat_template.json") && !exists("chat_template.jinja")) else { return nil }

        // config.json is only read by the library for a model-type fallback
        // that a named tokenizer_class never reaches. It is still parsed, so
        // that a corrupt one is refused here the way the library refuses it.
        if exists("config.json"), parse(folder.appendingPathComponent("config.json")) == nil {
            return nil
        }
        guard let declared = parse(folder.appendingPathComponent("tokenizer_config.json")),
              var values = declared.dictionary(),
              declared.tokenizerClass?.string() != nil,
              let tokenizerData = parse(folder.appendingPathComponent("tokenizer.json")) else {
            return nil
        }

        var tokenizerConfig = declared
        let jinja = folder.appendingPathComponent("chat_template.jinja")
        if fileManager.fileExists(atPath: jinja.path),
           let chatTemplate = try? String(contentsOf: jinja, encoding: .utf8) {
            values["chat_template"] = Config(chatTemplate)
            tokenizerConfig = Config(values)
        }
        return Loaded(tokenizerConfig: tokenizerConfig, tokenizerData: tokenizerData)
    }

    /// Hands the configs to a background thread to be freed. A Gemma 4
    /// `tokenizer.json` is about a million nodes, and freeing them takes tens
    /// of milliseconds that the load does not need to wait for.
    static func releaseInBackground(_ loaded: consuming Loaded) {
        let retired = consume loaded
        DispatchQueue.global(qos: .utility).async { withExtendedLifetime(retired) {} }
    }

    // MARK: - Parsing

    /// Parses `url` with the reader options `HubApi.configuration(fileURL:)`
    /// uses. Nil for an unreadable, empty or malformed file.
    static func parse(_ url: URL) -> Config? {
        guard let data = try? Data(contentsOf: url), !data.isEmpty else { return nil }
        return data.withUnsafeBytes { (buffer: UnsafeRawBufferPointer) -> Config? in
            guard let base = buffer.baseAddress else { return nil }
            let flags: yyjson_read_flag = YYJSON_READ_ALLOW_INF_AND_NAN
                | YYJSON_READ_ALLOW_TRAILING_COMMAS | YYJSON_READ_ALLOW_BOM
            var error = yyjson_read_err()
            guard let document = yyjson_read_opts(
                UnsafeMutableRawPointer(mutating: base).assumingMemoryBound(to: CChar.self),
                buffer.count, flags, nil, &error) else { return nil }
            defer { yyjson_doc_free(document) }
            guard let root = yyjson_doc_get_root(document) else { return nil }
            return convert(root, parallel: true)
        }
    }

    /// Containers at least this large are converted in parallel chunks. Only
    /// a vocabulary and a merge list are this big.
    static let parallelThreshold = 8_192

    private static let null: Config = Config([BinaryDistinctString: Config]())["null"]

    /// The conversion of `YYJSONParser.convertToConfig`, node for node.
    static func convert(_ value: UnsafeMutablePointer<yyjson_val>, parallel: Bool) -> Config {
        if yyjson_is_null(value) {
            return null
        } else if yyjson_is_bool(value) {
            return Config(yyjson_get_bool(value))
        } else if yyjson_is_uint(value) {
            let unsigned = yyjson_get_uint(value)
            return unsigned > UInt64(Int.max) ? Config(Float(unsigned)) : Config(Int(unsigned))
        } else if yyjson_is_sint(value) {
            let signed = yyjson_get_sint(value)
            if signed < Int64(Int.min) || signed > Int64(Int.max) {
                return Config(Float(signed))
            }
            return Config(Int(signed))
        } else if yyjson_is_real(value) {
            return Config(Float(yyjson_get_real(value)))
        } else if yyjson_is_str(value) {
            return Config(string(value))
        } else if yyjson_is_arr(value) {
            return convertArray(value, parallel: parallel)
        } else if yyjson_is_obj(value) {
            return convertObject(value, parallel: parallel)
        }
        return null
    }

    private static func string(_ value: UnsafeMutablePointer<yyjson_val>) -> String {
        guard let pointer = yyjson_get_str(value) else { return "" }
        return String(decoding: UnsafeRawBufferPointer(start: pointer, count: yyjson_get_len(value)),
                      as: UTF8.self)
    }

    private static func convertArray(_ array: UnsafeMutablePointer<yyjson_val>, parallel: Bool) -> Config {
        var elements: [UnsafeMutablePointer<yyjson_val>] = []
        elements.reserveCapacity(Int(yyjson_arr_size(array)))
        var iterator = yyjson_arr_iter()
        yyjson_arr_iter_init(array, &iterator)
        while let element = yyjson_arr_iter_next(&iterator) {
            elements.append(element)
        }

        guard parallel, elements.count >= parallelThreshold else {
            return Config(elements.map { convert($0, parallel: parallel) })
        }
        let converted = [Config](unsafeUninitializedCapacity: elements.count) { buffer, count in
            nonisolated(unsafe) let output = buffer.baseAddress!
            nonisolated(unsafe) let items = elements
            forEachChunk(of: items.count) { range in
                for index in range {
                    (output + index).initialize(to: convert(items[index], parallel: false))
                }
            }
            count = items.count
        }
        return Config(converted)
    }

    private static func convertObject(_ object: UnsafeMutablePointer<yyjson_val>, parallel: Bool) -> Config {
        let size = Int(yyjson_obj_size(object))
        var keys: [UnsafeMutablePointer<yyjson_val>] = []
        keys.reserveCapacity(size)
        var iterator = yyjson_obj_iter()
        yyjson_obj_iter_init(object, &iterator)
        while let key = yyjson_obj_iter_next(&iterator) {
            keys.append(key)
        }

        @Sendable
        func entry(_ key: UnsafeMutablePointer<yyjson_val>, nested: Bool) -> (BinaryDistinctString, Config)? {
            guard yyjson_get_str(key) != nil, let value = yyjson_obj_iter_get_val(key) else { return nil }
            return (BinaryDistinctString(string(key)), convert(value, parallel: nested))
        }

        // Insert in document order into a dictionary of the same capacity, so
        // a repeated key keeps its last value as the library's loop does.
        var result: [BinaryDistinctString: Config] = Dictionary(minimumCapacity: size)
        guard parallel, keys.count >= parallelThreshold else {
            for key in keys {
                if let (name, value) = entry(key, nested: parallel) { result[name] = value }
            }
            return Config(result)
        }
        let entries = [(BinaryDistinctString, Config)?](unsafeUninitializedCapacity: keys.count) { buffer, count in
            nonisolated(unsafe) let output = buffer.baseAddress!
            nonisolated(unsafe) let items = keys
            forEachChunk(of: items.count) { range in
                for index in range {
                    (output + index).initialize(to: entry(items[index], nested: false))
                }
            }
            count = items.count
        }
        for case let (name, value)? in entries {
            result[name] = value
        }
        return Config(result)
    }

    /// Runs `body` over `0..<count` split into contiguous chunks on all cores.
    private static func forEachChunk(of count: Int, _ body: @Sendable (Range<Int>) -> Void) {
        let chunks = min(count, ProcessInfo.processInfo.activeProcessorCount * 4)
        let chunkSize = (count + chunks - 1) / chunks
        DispatchQueue.concurrentPerform(iterations: chunks) { chunk in
            let start = chunk * chunkSize
            let end = min(count, start + chunkSize)
            if start < end { body(start..<end) }
        }
    }
}
