package hu.constellation.finder.vision

/** A detected star in frame pixel coordinates. `brightness` is the integrated (background-subtracted) flux. */
data class Star(val x: Double, val y: Double, val brightness: Double)
