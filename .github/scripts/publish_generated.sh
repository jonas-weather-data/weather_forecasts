#!/usr/bin/env bash
set -Eeuo pipefail

# Veröffentlicht nur die Dateien, die dieser Workflow-Lauf tatsächlich
# verändert hat. Bei jedem Versuch wird der aktuelle Remote-Stand geladen;
# anschließend werden genau diese Dateien darauf wiederhergestellt.
# Dadurch bleiben parallele Commits anderer Workflows erhalten.

if (( $# < 2 )); then
  echo "Aufruf: publish_generated.sh <commit-message> <path> [<path> ...]" >&2
  exit 2
fi

message="$1"
shift
pathspecs=("$@")
branch="${GITHUB_REF_NAME:-main}"

if [[ -z "$message" || ${#pathspecs[@]} -eq 0 ]]; then
  echo "Commit-Nachricht oder Pfadliste fehlt." >&2
  exit 2
fi

git config user.name "github-actions[bot]"
git config user.email "41898282+github-actions[bot]@users.noreply.github.com"

backup_root="$(mktemp -d)"
manifest="$backup_root/manifest.bin"
trap 'rm -rf "$backup_root"' EXIT
: > "$manifest"

# Zunächst ausschließlich die vorgesehenen Ausgabeordner/-dateien stagen.
git add -f -A -- "${pathspecs[@]}"
set +e
git diff --cached --quiet
stage_status=$?
set -e

if [[ $stage_status -eq 0 ]]; then
  echo "Keine Änderungen zum Veröffentlichen vorhanden."
  exit 0
elif [[ $stage_status -ne 1 ]]; then
  echo "Git konnte die Änderungen nicht prüfen (Exitcode $stage_status)." >&2
  exit "$stage_status"
fi

mapfile -d '' -t changed_paths < <(git diff --cached --name-only -z)
if (( ${#changed_paths[@]} == 0 )); then
  echo "Keine geänderten Dateien gefunden."
  exit 0
fi

# Änderungen unabhängig vom Checkout-Stand sichern; auch Löschungen festhalten.
for path in "${changed_paths[@]}"; do
  if [[ -e "$path" || -L "$path" ]]; then
    mkdir -p "$backup_root/files/$(dirname "$path")"
    cp -a -- "$path" "$backup_root/files/$path"
    printf 'present\0%s\0' "$path" >> "$manifest"
  else
    printf 'deleted\0%s\0' "$path" >> "$manifest"
  fi
done

echo "Zu veröffentlichende Dateien: ${#changed_paths[@]}"

for attempt in {1..10}; do
  echo "Git-Synchronisierung und Push: Versuch ${attempt}/10 ..."

  if ! git fetch --no-tags --depth=1 origin \
      "+refs/heads/${branch}:refs/remotes/origin/${branch}"; then
    echo "Fetch fehlgeschlagen; erneuter Versuch."
    sleep "$((attempt < 5 ? attempt : 5))"
    continue
  fi

  # Den Arbeitsbaum auf den neuesten Remote-Stand setzen.
  git reset --hard "refs/remotes/origin/${branch}"

  # Nur die von diesem Lauf veränderten Dateien zurückspielen.
  while IFS= read -r -d '' state && IFS= read -r -d '' path; do
    rm -f -- "$path"
    if [[ "$state" == "present" ]]; then
      mkdir -p "$(dirname "$path")"
      cp -a -- "$backup_root/files/$path" "$path"
    fi
    git add -f -A -- "$path"
  done < "$manifest"

  set +e
  git diff --cached --quiet
  diff_status=$?
  set -e

  if [[ $diff_status -eq 0 ]]; then
    echo "Die erzeugten Dateien sind bereits im aktuellen Remote-Stand enthalten."
    exit 0
  elif [[ $diff_status -ne 1 ]]; then
    echo "Git konnte die Änderungen nicht prüfen (Exitcode $diff_status)." >&2
    exit "$diff_status"
  fi

  git commit -m "$message"

  if git push origin "HEAD:refs/heads/${branch}"; then
    echo "Erfolgreich nach ${branch} übertragen."
    exit 0
  fi

  echo "Remote wurde parallel verändert oder Push war vorübergehend nicht möglich."
  sleep "$((attempt < 5 ? attempt : 5))"
done

echo "Push nach zehn Synchronisierungsversuchen fehlgeschlagen." >&2
exit 1
