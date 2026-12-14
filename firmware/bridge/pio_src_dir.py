# PlatformIO pre-script for [env:bridge]: build firmware/bridge instead of the car's src_dir.
Import("env")  # noqa: F821  (provided by PlatformIO)

env.Replace(PROJECT_SRC_DIR=env.subst("$PROJECT_DIR/bridge"))  # noqa: F821
