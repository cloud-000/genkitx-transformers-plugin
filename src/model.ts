import {
    Genkit,
    z,
    type GenerateRequest,
    type GenerateResponseData,
    type MessageData,
    type StreamingCallback,
    type GenerateResponseChunkData,
} from "genkit";
import {
    pipeline,
    type TextGenerationPipeline,
} from "@huggingface/transformers";
import { detectBestDevice } from "./device.js";

const pipelineCache = new Map<string, TextGenerationPipeline>();

interface LocalModelOptions {
    device?: string;
    dtype?: string;
}

export function registerLocalModel(
    ai: Genkit,
    modelId: string,
    { device, dtype }: LocalModelOptions,
) {
    ai.defineModel(
        {
            name: `localAI/${modelId}`,
            label: `Local: ${modelId}`,
            supports: { multiturn: true },
        },
        async (
            request: GenerateRequest,
            streamingCallback?: StreamingCallback<GenerateResponseChunkData>,
        ): Promise<GenerateResponseData> => {
            // Lazy-load and cache the pipeline
            if (!pipelineCache.has(modelId)) {
                const resolvedDevice =
                    device === "auto" ? await detectBestDevice() : device;

                const pipe = await pipeline("text-generation", modelId, {
                    device: resolvedDevice as any,
                    dtype: dtype as any,
                    progress_callback: (p: any) => {
                        // You could surface this via streamingCallback or a custom event
                    },
                });
                pipelineCache.set(modelId, pipe as TextGenerationPipeline);
            }

            const pipe = pipelineCache.get(modelId)!;

            // Convert Genkit messages to format expected by transformers.js
            const messages = request.messages.map((m) => ({
                role: m.role,
                content: m.content.map((c) => c.text || "").join(""),
            }));

            // Use the tokenizer's chat template if available
            const prompt = pipe.tokenizer.apply_chat_template(messages, {
                tokenize: false,
                add_generation_prompt: true,
            }) as string;

            // Streaming via token callbacks
            const chunks: string[] = [];
            await pipe(prompt, {
                max_new_tokens: (request.config as any)?.maxOutputTokens ?? 512,
                temperature: (request.config as any)?.temperature ?? 1.0,
                do_sample: true,
                callback_function: (beams: any) => {
                    const token = pipe.tokenizer.decode(
                        [beams[0].output_token_ids.at(-1)],
                        { skip_special_tokens: true },
                    );
                    chunks.push(token);
                    streamingCallback?.({
                        index: 0,
                        content: [{ text: token }],
                    });
                },
            });

            return {
                message: {
                    role: "model",
                    content: [{ text: chunks.join("") }],
                },
                finishReason: "stop",
            };
        },
    );
}
