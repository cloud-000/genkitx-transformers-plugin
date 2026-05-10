import {
    Genkit,
    z,
    type GenerateRequest,
    type GenerateResponseData,
} from "genkit";
import {
    pipeline,
    type TextGenerationPipeline,
} from "@huggingface/transformers";
import { detectBestDevice } from "./device.js";
import type { modelTypeSpecific } from "./index.js";
import { NAME } from "./constants.js";

const pipelineCache = new Map<string, TextGenerationPipeline>();

interface LocalModelOptions {
    device?: string;
    dtype?: string;
}

let defaultConfig = {
    max_new_tokens: 128,
    temperature: 0.7,
    do_sample: true,
};

let defaultJinja = `{% if system_message %}
{{ "System: " + system_message + "\n" }}
{% endif %}
{% if user_message %}
{{ "User: " + user_message + "\n" }}
{% endif %}
{{ "Assistant: " }}`;

export function registerLocalModel(
    ai: Genkit,
    modelId: string | modelTypeSpecific,
    { device, dtype }: LocalModelOptions,
) {
    if (typeof modelId !== "string") {
        dtype = modelId.dtype ?? dtype;
        modelId = modelId.name;
    }
    ai.defineModel(
        {
            name: `${NAME}/${modelId}`,
            label: `Local: ${modelId}`,
            configSchema: z.object({
                chatMode: z.boolean().optional(),
                config: z.any().optional(),
            }),
            supports: { multiturn: true },
        },
        async (request: GenerateRequest): Promise<GenerateResponseData> => {
            let { chatMode = false } = request.config;

            // Lazy-load and cache the pipeline
            if (!pipelineCache.has(modelId)) {
                const resolvedDevice =
                    device === "auto" ? await detectBestDevice() : device;

                const pipe = await pipeline("text-generation", modelId, {
                    device: resolvedDevice as any,
                    dtype: dtype as any,
                });
                pipelineCache.set(modelId, pipe as TextGenerationPipeline);
            }

            const pipe = pipelineCache.get(modelId)!;

            let prompt: string | { role: string; content: string }[];
            if (chatMode) {
                // Convert Genkit messages to format expected by transformers.js
                prompt = request.messages.map((m) => ({
                    role: m.role,
                    content: m.content.map((c) => c.text || "").join(""),
                }));
                // Use the tokenizer's chat template if available
                pipe.tokenizer.chat_template =
                    pipe.tokenizer.chat_template ?? defaultJinja;
                prompt = pipe.tokenizer.apply_chat_template(prompt, {
                    tokenize: false,
                    // add_generation_prompt: true,
                }) as string;
            } else {
                prompt = request.messages[0]!.content.map((m) => m.text).join(
                    "",
                );
            }
            let finalText = await pipe(
                prompt,
                Object.assign(defaultConfig, request.config.config ?? {}),
            );
            return {
                message: {
                    role: "model",
                    content: [{ text: finalText[0]?.generated_text as string }],
                },
                finishReason: "stop",
            };
            // return finalText;
        },
    );
}
