# TUFF 12.1.2

## Sandbox image

- The web and file sandbox uses a new image with Python 3.12.16, pypdf 7.2.0 and the current Debian security updates to glibc, zlib and OpenSSL.
- The image no longer trusts three emSign certificate roots that browsers have removed.
- TUFF downloads the new image the next time the sandbox starts.
- Thanks to Alexander Weinstock ([@Osiriss664](https://github.com/Osiriss664)) for the update ([sandbox#2](https://github.com/tuff-app/sandbox/pull/2)).

## Compatibility

This patch uses the existing inference engines. Models, chats and settings are preserved. The app is ad-hoc signed and not notarized.
