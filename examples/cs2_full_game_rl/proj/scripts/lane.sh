#!/usr/bin/env bash
# Portable git-worktree lane manager for parallel agent swarms.
#
# Usage:
#   lane.sh create <name> [--files "src/a.c src/b.c"] [--base main]
#   lane.sh status
#   lane.sh merge  <name> [--gate "make -j && ./verify --tier 3"] [--base main] [--allow-extra-files]
#   lane.sh clean  <name> [--force]
#
# Creates sibling worktrees under ../<repo>-wt/<name> on branch wt/<name>,
# records declared file ownership, enforces ownership + gate checks on merge,
# and cleans up worktrees and branches safely.

set -euo pipefail

die() {
  echo "lane.sh: error: $*" >&2
  exit 1
}

repo_root() {
  git rev-parse --show-toplevel 2>/dev/null || die "not inside a git repository"
}

git_common_dir() {
  git rev-parse --git-common-dir 2>/dev/null || die "could not locate git common dir"
}

validate_name() {
  local name="$1"
  [[ "$name" =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$ ]] || die "invalid lane name '$name'"
}

wt_root_dir() {
  local root="$1"
  local parent base
  parent="$(dirname "$root")"
  base="$(basename "$root")"
  echo "${parent}/${base}-wt"
}

meta_dir() {
  local common
  common="$(git_common_dir)"
  mkdir -p "${common}/lanes"
  echo "${common}/lanes"
}

cmd_create() {
  [[ $# -ge 1 ]] || die "usage: lane.sh create <name> [--files \"f1 f2\"] [--base main]"
  local name="$1"; shift
  validate_name "$name"

  local files="" base=""
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --files) files="${2:-}"; shift 2 ;;
      --base)  base="${2:-}"; shift 2 ;;
      *) die "unknown option for create: $1" ;;
    esac
  done

  local root wt_parent wt_path branch mdir
  root="$(repo_root)"
  if [[ -z "$base" ]]; then
    base="$(git -C "$root" rev-parse --abbrev-ref HEAD)"
  fi
  wt_parent="$(wt_root_dir "$root")"
  wt_path="${wt_parent}/${name}"
  branch="wt/${name}"
  mdir="$(meta_dir)"

  [[ ! -e "$wt_path" ]] || die "worktree path already exists: $wt_path"
  if git -C "$root" show-ref --verify --quiet "refs/heads/${branch}"; then
    die "branch already exists: $branch"
  fi

  mkdir -p "$wt_parent"
  git -C "$root" worktree add -b "$branch" "$wt_path" "$base" >/dev/null

  printf "%s\n" "$base" > "${mdir}/${name}.base"
  : > "${mdir}/${name}.files"
  if [[ -n "$files" ]]; then
    for f in $files; do
      printf "%s\n" "$f" >> "${mdir}/${name}.files"
    done
  fi

  echo "Created lane '${name}'"
  echo "  worktree: ${wt_path}"
  echo "  branch:   ${branch} (from ${base})"
  if [[ -n "$files" ]]; then
    echo "  owned:    ${files}"
  else
    echo "  owned:    (unrestricted)"
  fi
}

cmd_status() {
  local root wt_parent mdir
  root="$(repo_root)"
  wt_parent="$(wt_root_dir "$root")"
  mdir="$(meta_dir)"

  printf "%-24s %-26s %-8s %-10s %s\n" "LANE" "BRANCH" "AHEAD" "DIRTY" "WORKTREE"
  local found=0
  if [[ -d "$wt_parent" ]]; then
    for wt in "${wt_parent}"/*; do
      [[ -d "$wt" ]] || continue
      found=1
      local name branch base ahead dirty
      name="$(basename "$wt")"
      branch="$(git -C "$wt" rev-parse --abbrev-ref HEAD 2>/dev/null || echo "detached")"
      base="HEAD"
      if [[ -f "${mdir}/${name}.base" ]]; then
        base="$(cat "${mdir}/${name}.base")"
      fi
      ahead="$(git -C "$wt" rev-list --count "${base}..HEAD" 2>/dev/null || echo "?")"
      if [[ -n "$(git -C "$wt" status --porcelain 2>/dev/null)" ]]; then
        dirty="yes"
      else
        dirty="no"
      fi
      printf "%-24s %-26s %-8s %-10s %s\n" "$name" "$branch" "$ahead" "$dirty" "$wt"
    done
  fi
  if [[ "$found" -eq 0 ]]; then
    echo "(no active lanes under ${wt_parent})"
  fi
}

check_ownership() {
  local root="$1" name="$2" base="$3" branch="$4"
  local mdir files_cfg
  mdir="$(meta_dir)"
  files_cfg="${mdir}/${name}.files"
  [[ -s "$files_cfg" ]] || return 0

  local changed
  changed="$(git -C "$root" diff --name-only "${base}...${branch}")"
  [[ -n "$changed" ]] || return 0

  local violations=""
  while IFS= read -r path; do
    [[ -n "$path" ]] || continue
    # Always allow a lane's own divergence ledger row
    if [[ "$path" == "tests/divergences/${name}.tsv" ]]; then
      continue
    fi
    if ! grep -Fxq "$path" "$files_cfg"; then
      violations+="${path}"$'\n'
    fi
  done <<< "$changed"

  if [[ -n "$violations" ]]; then
    echo "lane.sh: ownership check failed for '${name}'; unowned files modified:" >&2
    printf "  %s\n" $violations >&2
    echo "Allowed files ($(cat "$files_cfg" | tr '\n' ' ')) plus tests/divergences/${name}.tsv." >&2
    echo "Re-run with --allow-extra-files to override intentionally." >&2
    exit 1
  fi
}

cmd_merge() {
  [[ $# -ge 1 ]] || die "usage: lane.sh merge <name> [--gate \"cmd\"] [--base main] [--allow-extra-files]"
  local name="$1"; shift
  validate_name "$name"

  local gate="" base="" allow_extra=0
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --gate) gate="${2:-}"; shift 2 ;;
      --base) base="${2:-}"; shift 2 ;;
      --allow-extra-files) allow_extra=1; shift ;;
      *) die "unknown option for merge: $1" ;;
    esac
  done

  local root wt_path branch mdir
  root="$(repo_root)"
  mdir="$(meta_dir)"
  wt_path="$(wt_root_dir "$root")/${name}"
  branch="wt/${name}"

  if [[ -z "$base" ]]; then
    if [[ -f "${mdir}/${name}.base" ]]; then
      base="$(cat "${mdir}/${name}.base")"
    else
      base="$(git -C "$root" rev-parse --abbrev-ref HEAD)"
    fi
  fi

  [[ -d "$wt_path" ]] || die "worktree not found: $wt_path"
  [[ -z "$(git -C "$wt_path" status --porcelain)" ]] || die "lane '${name}' has uncommitted changes in ${wt_path}"
  [[ -z "$(git -C "$root" status --porcelain)" ]] || die "root repository has uncommitted changes in ${root}"

  if [[ "$allow_extra" -eq 0 ]]; then
    check_ownership "$root" "$name" "$base" "$branch"
  fi

  if [[ -n "$gate" ]]; then
    echo "Running lane gate in ${wt_path}: ${gate}"
    (cd "$wt_path" && eval "$gate") || die "lane gate failed in ${wt_path}"
  fi

  local cur_branch prev_sha
  cur_branch="$(git -C "$root" rev-parse --abbrev-ref HEAD)"
  [[ "$cur_branch" == "$base" ]] || die "root repo is on '${cur_branch}', expected '${base}'"
  prev_sha="$(git -C "$root" rev-parse HEAD)"

  git -C "$root" merge --no-ff "$branch" -m "Merge lane ${name} (${branch}) into ${base}" >/dev/null || {
    git -C "$root" merge --abort >/dev/null 2>&1 || true
    die "merge conflict merging ${branch} into ${base}; aborted cleanly"
  }

  if [[ -n "$gate" ]]; then
    echo "Re-running gate on merged ${base} in ${root}: ${gate}"
    if ! (cd "$root" && eval "$gate"); then
      git -C "$root" reset --hard "$prev_sha" >/dev/null
      die "post-merge gate failed on ${base}; reset ${base} back to ${prev_sha}"
    fi
  fi

  local new_sha
  new_sha="$(git -C "$root" rev-parse --short HEAD)"
  echo "Merged lane '${name}' cleanly into '${base}' at ${new_sha}"
}

cmd_clean() {
  [[ $# -ge 1 ]] || die "usage: lane.sh clean <name> [--force]"
  local name="$1"; shift
  validate_name "$name"

  local force=0
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --force) force=1; shift ;;
      *) die "unknown option for clean: $1" ;;
    esac
  done

  local root wt_path branch mdir
  root="$(repo_root)"
  mdir="$(meta_dir)"
  wt_path="$(wt_root_dir "$root")/${name}"
  branch="wt/${name}"

  if [[ -d "$wt_path" ]]; then
    if [[ "$force" -eq 1 ]]; then
      git -C "$root" worktree remove --force "$wt_path"
    else
      git -C "$root" worktree remove "$wt_path"
    fi
  fi

  if git -C "$root" show-ref --verify --quiet "refs/heads/${branch}"; then
    if [[ "$force" -eq 1 ]]; then
      git -C "$root" branch -D "$branch" >/dev/null
    else
      git -C "$root" branch -d "$branch" >/dev/null
    fi
  fi

  rm -f "${mdir}/${name}.files" "${mdir}/${name}.base"
  echo "Cleaned lane '${name}'"
}

[[ $# -ge 1 ]] || die "usage: lane.sh <create|status|merge|clean> ..."
subcmd="$1"; shift
case "$subcmd" in
  create) cmd_create "$@" ;;
  status) cmd_status "$@" ;;
  merge)  cmd_merge "$@" ;;
  clean)  cmd_clean "$@" ;;
  -h|--help)
    sed -n '2,12p' "$0"
    ;;
  *) die "unknown subcommand '$subcmd' (expected create|status|merge|clean)" ;;
esac
