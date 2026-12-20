import Foundation

/// Bridges newline-delimited JSON-RPC 2.0 MCP traffic on stdin/stdout to the
/// local TUFF HTTP server's `POST /mcp` endpoint.
func runMCPStdioBridge(endpoint: URL, apiKey: String?) -> Int32 {
    let session = URLSession(configuration: .ephemeral)
    let stdout = FileHandle.standardOutput
    while let line = readLine(strippingNewline: true) {
        let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { continue }
        var request = URLRequest(url: endpoint)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.setValue("application/json", forHTTPHeaderField: "Accept")
        if let apiKey, !apiKey.isEmpty {
            request.setValue("Bearer \(apiKey)", forHTTPHeaderField: "Authorization")
        }
        request.httpBody = Data(trimmed.utf8)
        request.timeoutInterval = 300

        let semaphore = DispatchSemaphore(value: 0)
        final class Box: @unchecked Sendable {
            var data: Data?
            var statusCode = 0
            var error: Error?
        }
        let box = Box()
        let task = session.dataTask(with: request) { data, response, error in
            box.data = data
            box.statusCode = (response as? HTTPURLResponse)?.statusCode ?? 0
            box.error = error
            semaphore.signal()
        }
        task.resume()
        semaphore.wait()

        let isNotification: Bool = {
            guard let obj = (try? JSONSerialization.jsonObject(with: Data(trimmed.utf8))) as? [String: Any] else {
                return false
            }
            return obj["id"] == nil
        }()

        if let error = box.error {
            if !isNotification {
                let reply = makeBridgeError(from: trimmed, code: -32000,
                                            message: "Could not reach TUFF server at \(endpoint.absoluteString): \(error.localizedDescription)")
                stdout.write(reply)
            }
            continue
        }
        if isNotification {
            continue
        }
        if box.statusCode >= 400 {
            let bodyText = box.data.map { String(decoding: $0, as: UTF8.self) } ?? ""
            let reply = makeBridgeError(from: trimmed, code: -32000,
                                        message: "TUFF server returned HTTP \(box.statusCode): \(bodyText)")
            stdout.write(reply)
            continue
        }
        if box.statusCode == 202 {
            let reply = makeBridgeError(from: trimmed, code: -32000,
                                        message: "TUFF server returned unexpected HTTP 202 for request")
            stdout.write(reply)
            continue
        }
        guard let data = box.data, !data.isEmpty else {
            let reply = makeBridgeError(from: trimmed, code: -32000,
                                        message: "TUFF server returned an empty response (HTTP \(box.statusCode))")
            stdout.write(reply)
            continue
        }
        // Emit compact single-line JSON-RPC per the MCP stdio framing rule.
        if let object = try? JSONSerialization.jsonObject(with: data),
           let compact = try? JSONSerialization.data(withJSONObject: object) {
            stdout.write(compact)
            stdout.write(Data([0x0A]))
        } else {
            stdout.write(data)
            if data.last != 0x0A { stdout.write(Data([0x0A])) }
        }
    }
    return 0
}

private func makeBridgeError(from rawRequest: String, code: Int, message: String) -> Data {
    let requestObj = (try? JSONSerialization.jsonObject(with: Data(rawRequest.utf8))) as? [String: Any]
    let id = requestObj?["id"] ?? NSNull()
    let envelope: [String: Any] = [
        "jsonrpc": "2.0",
        "id": id,
        "error": ["code": code, "message": message],
    ]
    var data = (try? JSONSerialization.data(withJSONObject: envelope, options: [.sortedKeys])) ?? Data("{}".utf8)
    data.append(0x0A)
    return data
}
