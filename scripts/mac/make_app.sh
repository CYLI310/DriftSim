#!/bin/bash
# Build the two Mac apps:
#   DriftSim.app  starts the dataset GUI server in the background and opens it in the browser
#   DriftCar.app  drives the real car from this Mac (driftsim-live with the Drive panel: the laptop is
#                 the car's transmitter, no receiver needed)
# Double-click either again to open or stop it.
#
#   scripts/mac/make_app.sh                  builds both in the repository folder
#   scripts/mac/make_app.sh ~/Applications   builds them there instead
#
# The apps run scripts/driftsim-gui.sh / scripts/driftcar-app.sh from this checkout, so you can drag them
# to the Dock or copy them anywhere; rebuild them if you move the repository.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
DEST="${1:-$REPO}"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
mkdir -p "$DEST"

# icon (skipped if no Python with Pillow is around; the apps then have the default script icon)
PY=""
for p in "$REPO/.venv/bin/python" "$REPO/../.venv/bin/python" "$(command -v python3 2>/dev/null)"; do
    if [ -n "$p" ] && [ -x "$p" ] && "$p" -c "import PIL, numpy" >/dev/null 2>&1; then PY="$p"; break; fi
done
ICNS=""
if [ -n "$PY" ] && "$PY" "$HERE/make_icon.py" "$TMP/icon.png"; then
    mkdir "$TMP/App.iconset"
    for size in 16 32 128 256 512; do
        sips -z $size $size "$TMP/icon.png" --out "$TMP/App.iconset/icon_${size}x${size}.png" >/dev/null
        sips -z $((size * 2)) $((size * 2)) "$TMP/icon.png" --out "$TMP/App.iconset/icon_${size}x${size}@2x.png" >/dev/null
    done
    iconutil -c icns -o "$TMP/app.icns" "$TMP/App.iconset"
    ICNS="$TMP/app.icns"
else
    echo "note: no Python with Pillow and NumPy found, keeping the default icon"
fi

build() {   # $1 = app name, $2 = AppleScript source, $3 = bundle id
    local APP="$DEST/$1.app" RES="$DEST/$1.app/Contents/Resources"
    if [ -e "$APP" ]; then
        # only replace an app this script built
        [ -f "$RES/repo_path" ] || { echo "$APP exists and was not built by this script; not replacing it." >&2; return 1; }
        rm -rf "$APP"
    fi
    osacompile -o "$APP" "$HERE/$2"
    printf '%s\n' "$REPO" > "$RES/repo_path"
    if [ -n "$ICNS" ]; then
        cp "$ICNS" "$RES/applet.icns"
        rm -f "$RES/Assets.car"                                   # it would take precedence over applet.icns
        /usr/libexec/PlistBuddy -c "Delete :CFBundleIconName" "$APP/Contents/Info.plist" 2>/dev/null || true
    fi
    plist() { /usr/libexec/PlistBuddy -c "Set :$1 $2" "$APP/Contents/Info.plist" 2>/dev/null ||
              /usr/libexec/PlistBuddy -c "Add :$1 string $2" "$APP/Contents/Info.plist"; }
    plist CFBundleIdentifier "$3"
    plist CFBundleName "$1"
    codesign --force --sign - "$APP" 2>/dev/null     # re-seal after the edits (ad-hoc, local use)
    touch "$APP"                                      # make Finder pick up the new icon
    echo "built $APP"
}

build DriftSim DriftSim.applescript local.driftsim.gui
build DriftCar DriftCar.applescript local.driftsim.car
