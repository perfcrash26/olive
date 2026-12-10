# Sourced by the check and Cemu scripts: the Docker images, the games folder and how a Cemu host is chosen.
# Defaults below; tools/local.env (not in git) overrides any of them for one machine or workspace.
#   TOOLS_IMAGE  image with devkitPPC, Python and git (check-settings, check-titles)
#   CEMU_IMAGE   image with Cemu and cemu-run (run-cemu, cemu-battery)
#   OLIVE_GAMES  folder of game dumps: <game>/cdrom0, hdd0 (check-all)
#   cemu_claim <what>  prints "<docker context> <claim id>" of a free Cemu host; cemu_release <claim id>
TOOLS_IMAGE="${TOOLS_IMAGE:-wut-tools:latest}"
CEMU_IMAGE="${CEMU_IMAGE:-cemu-codegen:latest}"
cemu_claim() { echo "${CTX:?set CTX to the Docker context of a Cemu host} -"; }
cemu_release() { :; }
HOST_SH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[ -f "$HOST_SH_DIR/local.env" ] && . "$HOST_SH_DIR/local.env"
export TOOLS_IMAGE CEMU_IMAGE
