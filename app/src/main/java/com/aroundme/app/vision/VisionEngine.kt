package com.aroundme.app.vision

/** A loadable/unloadable on-device model stack backing one app feature. */
interface VisionEngine {
    val feature: Feature

    /** True while native resources (sessions, interpreters, camera) are live. */
    val isLoaded: Boolean

    /**
     * When true the arbiter unloads this engine as soon as its use() block exits,
     * instead of keeping it resident for the next request. NAVIGATE needs this:
     * it owns the camera, which must go back to CameraX between sessions.
     */
    val releaseOnExit: Boolean get() = false

    /** Idempotent. Allocates native memory; may take seconds for large models. */
    suspend fun load()

    /** Idempotent. Must free ALL native memory before returning. */
    suspend fun unload()
}

enum class Feature { DESCRIBE, NAVIGATE, OCR }
