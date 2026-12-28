"""Opt-in guard. Importing a profile never imports the authoring host."""
import os
import sys

NATIVE = "bpy" in sys.modules and os.environ.get("MODELGEN_NATIVE") == "1"
