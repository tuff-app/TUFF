#!/usr/bin/env bash
# Test runner. Tests are grouped into lanes by what they need:
#
#   Scripts/test.sh              everything that needs nothing outside the
#                                repository: fast, then gpu
#   Scripts/test.sh fast         app, server, installer, formats, catalog.
#                                No GPU.
#   Scripts/test.sh gpu          Metal kernels, toy-model runners, tokenizers
#   Scripts/test.sh models       installed current models (reference output
#                                and exactness). Models are looked up in
#                                TUFF_TEST_MODELS_ROOT, or the app's folder.
#   Scripts/test.sh security     the command sandbox for real, and the live
#                                container and web checks when their own
#                                variables are set
#   Scripts/test.sh --build-only compile the package and tests, run nothing
#
# Anything after the lane goes to `swift test`, for example --filter Name.
# A test whose lane is not running shows as skipped, never as passed.
#
# Tests run serially: Metal tests share GPU state, and several app and server
# suites change process-wide state.

set -e

if [[ "${1:-}" == "--package-path" ]]; then
  shift 2
fi
build_only=false
lane=all
case "${1:-}" in
  --build-only) build_only=true; shift ;;
  fast|gpu|models|security|all) lane="$1"; shift ;;
esac

script_directory="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$script_directory/.."

ruby Scripts/check_brand_assets.rb
python3 Scripts/check_metal_function_constants.py

# SwiftPM does not add the developer Frameworks directory to the compiler's
# import search paths when the active toolchain is Command Line Tools. Tests
# use the system Testing framework, so supply the path for both compilation
# and linking without hard-coding a particular Xcode installation.
developer_directory="$(xcode-select -p)"
frameworks_directory="$developer_directory/Library/Developer/Frameworks"
developer_library_directory="$developer_directory/Library/Developer/usr/lib"
testing_flags=()
if [[ -d "$frameworks_directory/Testing.framework" ]]; then
  testing_flags=(
    -Xswiftc -F -Xswiftc "$frameworks_directory"
    -Xlinker -F -Xlinker "$frameworks_directory"
    -Xlinker -framework -Xlinker Testing
    -Xlinker -rpath -Xlinker "$frameworks_directory"
    -Xlinker -rpath -Xlinker "$developer_library_directory"
  )
fi

#Preview macros are an Xcode design-time feature. Command Line Tools ships the
# SwiftUI declaration but not the PreviewsMacros plugin, while `swift test`
# still builds the Mac executable in DEBUG. Keep previews available to app
# builds and omit only their DEBUG declarations for package tests.
preview_flags=(-Xswiftc -D -Xswiftc TUFF_NO_PREVIEWS)

# Tests that exercise the default app catalog are Gemma regression fixtures.
# A developer's saved GUI selection must not silently turn those into Qwen
# fixtures and change image budgets, model paths, or prompt behavior. Explicit
# test invocations can still override this when they intentionally cover Qwen.
export TUFF_MODEL="${TUFF_MODEL:-gemma4}"

# Model loads in tests hash every time instead of leaving verified-file
# records in the user's Caches folder. VerifiedFileMemoTests use their own.
export TUFF_VERIFIED_FILE_MEMO="${TUFF_VERIFIED_FILE_MEMO:-off}"

# Link against the current SDK so local test builds are stamped like the
# packaged app. Without this, SwiftPM stamps the deployment target (15.0) and
# macOS shows the legacy appearance. See Scripts/package_app.sh.
sdk_path="$(xcrun --sdk macosx --show-sdk-path)"
sdk_flags=(-Xswiftc -Xclang-linker -Xswiftc -isysroot -Xswiftc -Xclang-linker -Xswiftc "$sdk_path")

if [[ "$build_only" == true ]]; then
  exec swift build --build-tests "${testing_flags[@]}" "${preview_flags[@]}" "${sdk_flags[@]}" "$@"
fi

# The engine test target holds every test that touches Metal.
gpu_target='^TUFFTestsCore\.'
# Suites that run an installed model.
model_suites='(InklingReference|DeepSeekReference|PrismReference|VerifyExactness|FlintReference|NewModelToolSmoke|BonsaiTemplate|ChatMLEffort|InklingPrompt|DeepSeekPrompt|DeepSeekEngram|DecodeServiceConcurrent)Tests'
# Suites that need a real sandbox, container or network.
security_suites='(AppWorkspace|SandboxLive|SandboxFilesLive|SandboxWebLive|PinnedHTTPTransport)Tests'

# Point each real-model test at its installed folder, when it is there.
provide_model() {
  local variable="$1" folder="$2"
  if [[ -z "${!variable:-}" && -d "$models_root/$folder" ]]; then
    export "$variable=$models_root/$folder"
  fi
}

lane_flags=()
case "$lane" in
  fast) lane_flags=(--skip "$gpu_target") ;;
  gpu) lane_flags=(--filter "$gpu_target") ;;
  models)
    models_root="${TUFF_TEST_MODELS_ROOT:-$HOME/Library/Application Support/TUFF/Models}"
    provide_model TUFF_INKLING_OUTPUT inkling-2-mini.gturbo
    provide_model TUFF_INKLING_TOKENIZER_DIR inkling-2-mini.gturbo/tokenizer
    provide_model TUFF_DEEPSEEK_OUTPUT deepseek-v4.1-flash.gturbo
    provide_model TUFF_DEEPSEEK_TOKENIZER_DIR deepseek-v4.1-flash.gturbo/tokenizer
    provide_model TUFF_PRISM_2B_OUTPUT bonsai-2-2b.gturbo
    provide_model TUFF_PRISM_27B_OUTPUT bonsai-2.5-27b.gturbo
    provide_model TUFF_QWEN_DENSE_OUTPUT qwen38-27b.gturbo
    provide_model TUFF_FLINT_OUTPUT flint-40b.gturbo
    lane_flags=(--filter "$model_suites")
    ;;
  security)
    export TUFF_COMMAND_SANDBOX_TEST=1
    lane_flags=(--filter "$security_suites")
    ;;
esac

# Each serving test makes a private socket folder in the temporary directory,
# named by a digest of its throwaway profile, and unlinks only the socket.
# Remove the folders this run added. `rmdir` leaves any folder that still
# holds a socket, so a running TUFF host is never touched.
socket_folders() {
  find "${TMPDIR:-/tmp}" -maxdepth 1 -type d -name "tuff-serving-$(id -u)-*" 2>/dev/null | sort
}
socket_folders_before="$(socket_folders)"
remove_new_socket_folders() {
  comm -13 <(printf '%s\n' "$socket_folders_before") <(socket_folders) | while IFS= read -r folder; do
    [[ -n "$folder" ]] && rmdir "$folder" 2>/dev/null || true
  done
}
trap remove_new_socket_folders EXIT

swift test --no-parallel "${testing_flags[@]}" "${preview_flags[@]}" "${sdk_flags[@]}" "${lane_flags[@]}" "$@"
