#!/usr/bin/env bash
# Build the static libraries used by both Linux wheels and Docker in a fresh directory.
set -euo pipefail
mkdir "$1"
archive=boost_1_77_0.tar.bz2
if [[ -n ${PV_BOOST_ARCHIVE:-} ]]; then
    cp "$PV_BOOST_ARCHIVE" "$1/$archive"
else
    curl -q --proto '=https' -fsSL --retry 3 "https://archives.boost.io/release/1.77.0/source/$archive" -o "$1/$archive"
fi
cd "$1"
echo "fc9f85fc030e233142908241af7a846e60630aa7388de9a5fafb1f3a26840854  $archive" | sha256sum -c -
tar -xjf "$archive" --strip-components=1
rm "$archive"
./bootstrap.sh --with-libraries=filesystem,program_options,thread
./b2 -j2 --layout=system --stagedir="$PWD" link=static threading=multi cxxstd=17 variant=release stage
