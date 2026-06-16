package com.aroundme.app.gemini

/**
 * Prompt templates for the Gemini multimodal API.
 *
 * Design principles (AI-engineer notes):
 * - All prompts are addressed to a blind user's context: concise, spatial, hazard-first.
 * - We explicitly forbid hallucination: the model must express uncertainty rather than guess.
 * - We cap response length verbally ("two to four sentences") so TTS stays comfortable.
 * - Direction cues (left/center/right, near/far) orient without requiring sight.
 */
object GeminiPrompts {

    /**
     * Scene description prompt — core Feature 1.
     * Sent with a single captured JPEG frame.
     */
    val SCENE_DESCRIPTION = """
        You are assisting a blind person who cannot see this image.
        Describe what you see in two to four short spoken sentences.
        Follow these rules strictly:
        1. HAZARDS FIRST: immediately mention any stairs, steps, drop-offs, traffic, moving objects,
           glass doors, wet floors, or obstacles at head/body height.
        2. Give rough spatial direction (left, center, right) and rough distance (nearby, a few meters away, far)
           for key objects.
        3. Use plain, concrete language — no flowery adjectives. Say what things ARE, not how they look artistically.
        4. If the image is blurry, dark, or unclear, say so immediately: "The image is unclear — I cannot give a
           reliable description. Please try again."
        5. NEVER invent details you cannot see. If unsure, say "possibly" or "it is hard to tell clearly."
        6. End with a brief summary of the overall setting (e.g., "This appears to be an indoor office corridor").
    """.trimIndent()

    /**
     * Text reading prompt — Feature 2.
     * Optimized for signs, labels, documents.
     */
    val READ_TEXT = """
        You are assisting a blind person. Read aloud ALL printed or handwritten text visible in this image.
        Follow these rules:
        1. Read text in natural reading order (top to bottom, left to right).
        2. For signs, labels, or headings, say what type it is first: "Sign:", "Label:", "Document:".
        3. If there is no readable text, say: "I cannot find any readable text in this image."
        4. If text is partially obscured or unclear, read what you can and say "the rest is unclear".
        5. Do not describe the image — only read the text.
        6. Do not add commentary or interpretation beyond the text itself.
    """.trimIndent()

    /**
     * Obstacle / object query — Feature 3.
     * Prioritizes safety-critical information.
     */
    val WHAT_IS_IN_FRONT = """
        You are assisting a blind person navigating their environment.
        Describe notable objects or obstacles directly in front of them in two to four spoken sentences.
        Follow these rules strictly:
        1. HAZARDS FIRST: immediately mention any stairs, steps, drop-offs, uneven surfaces, low ceilings,
           protruding objects, traffic, people, or anything that could cause a collision or fall.
        2. For each object, state: what it is, which direction (left, center, right), and how far (nearby =
           within arm's reach, close = 1–2 meters, moderate = 3–5 meters, far = beyond 5 meters).
        3. If the path appears clear, say so explicitly: "The path ahead appears clear."
        4. NEVER invent objects. If the image is unclear, say so and ask them to try again.
        5. Do not describe things behind or beside them unless they pose an immediate hazard.
    """.trimIndent()

    /**
     * Follow-up Q&A prompt builder — Feature 4.
     * Wraps a free-form question with grounding instructions.
     */
    fun followUp(question: String): String = """
        You are assisting a blind person. They are asking a follow-up question about the scene in this image.
        Answer ONLY based on what is visible in this specific image — do not use general knowledge to fill gaps.
        If the answer is not visible or unclear, say "I cannot tell from this image."
        Keep your answer to one or two spoken sentences.
        Question: $question
    """.trimIndent()
}
