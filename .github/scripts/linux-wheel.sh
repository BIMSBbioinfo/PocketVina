#!/usr/bin/env bash
# Build from source and validate the installed artifact. Run from a Linux x86_64 checkout.
set -euo pipefail
export LC_ALL=C.UTF-8 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
unset PYTHONPATH POCKETVINA_ENGINE POCKETVINA_KERNEL_SRC POCKETVINA_KERNEL_CACHE \
      AUDITWHEEL_LD_LIBRARY_PATH LD_LIBRARY_PATH LD_PRELOAD
[[ $(uname -sm) == 'Linux x86_64' ]]
repo=$PWD
scripts="$repo/.github/scripts"
out=${1:-"$repo/dist"}
[[ ! -e "$out" && ! -L "$out" ]] || { echo "Output already exists: $out" >&2; exit 1; }
work=$(mktemp -d)
echo "Build evidence: $work"
mkdir "$work"/{src,plain,licensed,unpacked,syslibs}
python "$scripts/test_manylinux.py"
# Pin the Ubuntu Jammy amd64 archive before extracting any files.
deb=ocl-icd-libopencl1_2.2.14-3_amd64.deb
if [[ -n ${ICD_DEB:-} ]]; then
    cp "$ICD_DEB" "$work/$deb"
else
    curl -q --proto '=https' -fsSL --retry 3 "https://archive.ubuntu.com/ubuntu/pool/universe/o/ocl-icd/$deb" -o "$work/$deb"
fi
echo "9c4ecdb6b69f10157796f4eef6ead8f4f42532f9064ccf1e80f9b337719370a9  $work/$deb" | sha256sum -c -
dpkg-deb -x "$work/$deb" "$work/icd"
loader="$work/icd/usr/lib/x86_64-linux-gnu"
echo "3fc4989d3472c4c64dfe8a16642ebb07e7d5df3960db5f9247035f81d68b0a2b  $loader/libOpenCL.so.1.0.0" | sha256sum -c -
ln -s libOpenCL.so.1.0.0 "$loader/libOpenCL.so"
for so in libc.so.6 libstdc++.so.6 libm.so.6 libgcc_s.so.1 libdl.so.2 libpthread.so.0 ld-linux-x86-64.so.2; do
    ln -s "/usr/lib/x86_64-linux-gnu/$so" "$work/syslibs/$so"
done
if [[ -z ${PV_BOOST_ROOT:-} ]]; then
    (
        cd "$work"
        archive=boost_1_77_0.tar.bz2
        if [[ -n ${PV_BOOST_ARCHIVE:-} ]]; then
            cp "$PV_BOOST_ARCHIVE" "$archive"
        else
            curl -q --proto '=https' -fsSL --retry 3 "https://archives.boost.io/release/1.77.0/source/$archive" -o "$archive"
        fi
        echo "fc9f85fc030e233142908241af7a846e60630aa7388de9a5fafb1f3a26840854  $archive" | sha256sum -c -
        tar -xjf "$archive"
        cd boost_1_77_0
        ./bootstrap.sh --with-libraries=filesystem,program_options,thread
        ./b2 -j2 --layout=system --stagedir="$PWD" link=static threading=multi cxxstd=17 variant=release stage
    )
    PV_BOOST_ROOT="$work/boost_1_77_0"
fi
boost=$(realpath "$PV_BOOST_ROOT")
grep -q '^#define BOOST_LIB_VERSION "1_77"' "$boost/boost/version.hpp"
# Do not reuse the checkout's binary, generated metadata, or cached kernels.
tar --exclude='PocketVina-GPU' --exclude='*.bin' --exclude='__pycache__' --exclude='*.pyc' \
    --exclude='boost_1_77_0' --exclude='p2rank_2.5' --exclude='QuickVina2-GPU-2-1' \
    -cf - pyproject.toml setup.py MANIFEST.in README.md LICENSE LICENSES pocketvina tests example notebooks \
    | tar -xf - -C "$work/src"
cd "$work/src"
test ! -e pocketvina/PocketVina-GPU
test -s pocketvina/lib/search_launch.h
make -C pocketvina CXX=/usr/bin/gcc WORK_DIR=. STATIC_BOOST=1 BOOST_ROOT="$boost" \
    OPENCL_ROOT="${OPENCL_ROOT:-/usr}" OPENCL_LIB="$loader/libOpenCL.so" \
    CXXFLAGS="-ffile-prefix-map=$PWD/pocketvina=. -ffile-prefix-map=$boost=boost"
sha256sum pocketvina/PocketVina-GPU
bash "$scripts/check-kernels.sh"
# With no explicit distribution type, build makes the wheel from the new sdist.
"${BUILD_PYTHON:-python}" -m build --no-isolation --outdir "$work/plain" .
python "$scripts/package_linux.py" "$work"
twine check --strict dist/*
bash "$scripts/check-wheel.sh"
cd "$repo"
mkdir "$out"
cp "$work"/src/dist/* "$out/"
(cd "$out" && sha256sum -- *)
