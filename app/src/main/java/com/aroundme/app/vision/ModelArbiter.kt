package com.aroundme.app.vision

import android.util.Log
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext

/**
 * Gatekeeper for on-device model memory. The Florence-2 stack (DESCRIBE) and the
 * ARCore+YOLO stack (NAVIGATE) must never be resident together on an 8 GB device,
 * so loading either one first unloads the other. OCR (ML Kit, tens of MB) is
 * lightweight and conflicts with nothing at the memory level; its camera use is
 * serialized by the ViewModel state machine, not here.
 *
 * Engines stay loaded after use() returns so repeated requests skip the load cost,
 * except engines flagged [VisionEngine.releaseOnExit] (NAVIGATE — it holds the
 * camera). Eviction otherwise happens lazily when a conflicting feature loads.
 */
class ModelArbiter(private val engines: Map<Feature, VisionEngine>) {

    sealed class State {
        data object Idle : State()
        data class Loading(val feature: Feature) : State()
        data class Ready(val feature: Feature) : State()
        data class Switching(val from: Feature, val to: Feature) : State()
    }

    private val mutex = Mutex()
    private val _state = MutableStateFlow<State>(State.Idle)
    val state: StateFlow<State> = _state.asStateFlow()

    fun isLoaded(feature: Feature): Boolean = engines.getValue(feature).isLoaded

    /**
     * Run [block] with the engine for [feature] loaded. One mutex guards all
     * features: a NAVIGATE session runs entirely inside use(), so nothing else
     * can load mid-session. Callers must not nest use() calls (deadlock).
     */
    suspend fun <T> use(feature: Feature, block: suspend (VisionEngine) -> T): T =
        mutex.withLock {
            ensureLoadedLocked(feature)
            val engine = engines.getValue(feature)
            try {
                block(engine)
            } finally {
                if (engine.releaseOnExit && engine.isLoaded) {
                    // Unload must complete even when the caller was cancelled
                    // (nav stop cancels the collecting coroutine).
                    withContext(NonCancellable) {
                        runCatching { engine.unload() }
                            .onFailure { Log.e(TAG, "unload(${engine.feature}) failed", it) }
                        settleNativeMemory()
                        _state.value = State.Idle
                    }
                }
            }
        }

    /** Unload one engine (no-op if not loaded). */
    suspend fun release(feature: Feature) {
        mutex.withLock {
            val engine = engines.getValue(feature)
            if (engine.isLoaded) {
                engine.unload()
                settleNativeMemory()
            }
            _state.value = State.Idle
        }
    }

    suspend fun releaseAll() {
        mutex.withLock {
            engines.values.filter { it.isLoaded }.forEach {
                runCatching { it.unload() }
                    .onFailure { e -> Log.e(TAG, "unload(${it.feature}) failed", e) }
            }
            settleNativeMemory()
            _state.value = State.Idle
        }
    }

    private suspend fun ensureLoadedLocked(feature: Feature) {
        val target = engines.getValue(feature)
        if (target.isLoaded) return
        val losers = CONFLICTS[feature].orEmpty()
            .mapNotNull { engines[it] }
            .filter { it.isLoaded }
        losers.forEach { loser ->
            _state.value = State.Switching(from = loser.feature, to = feature)
            Log.i(TAG, "Unloading ${loser.feature} to make room for $feature")
            loser.unload()
        }
        if (losers.isNotEmpty()) settleNativeMemory()
        _state.value = State.Loading(feature)
        try {
            target.load()
            _state.value = State.Ready(feature)
        } catch (e: Exception) {
            runCatching { target.unload() }
            _state.value = State.Idle
            throw e
        }
    }

    // unload() already freed native buffers via close(); gc merely reclaims the
    // Java shells, and the brief delay lets allocation pressure settle before
    // the next large native allocation.
    private suspend fun settleNativeMemory() {
        System.gc()
        System.runFinalization()
        delay(100)
    }

    companion object {
        private const val TAG = "ModelArbiter"
        private val CONFLICTS = mapOf(
            Feature.DESCRIBE to setOf(Feature.NAVIGATE),
            Feature.NAVIGATE to setOf(Feature.DESCRIBE),
        )
    }
}
