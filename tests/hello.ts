import { genkit } from "genkit";
import { transformers } from "../src/index.js";
import { NAME } from "../src/constants.js";

const ai = genkit({
    plugins: [
        transformers({
            models: ["onnx-community/SmolLM2-360M-Instruct-ONNX"],
            device: "cpu",
            dtype: "q8",
        }),
    ],
});

async function runTest(modelId: string, trials: any[]) {
    console.log("--- Local AI Plugin Test ---");
    const modelName = `${NAME}/${modelId}`;

    console.log(`Model: ${modelName}`);
    console.log("----------------------------");

    let startTime, endTime;
    try {
        console.log(
            "Generating response (this will download the model if not cached)...",
        );
        for (let i = 0; i < trials.length; ++i) {
            let prompt = trials[i];
            if (!prompt) {
                continue;
            }
            console.log(`Trial ${i + 1}`);
            console.log(`Prompt: ${prompt}`);
            startTime = Date.now();
            const response = await ai.generate({
                model: modelName,
                messages: prompt,
                config: {
                    config: {
                        temperature: 0.8,
                    },
                    chatMode: true,
                },
            });
            endTime = Date.now();
            console.log(`Response received (${endTime - startTime})`);
            console.log("========================================");
            console.log(response.text || "(empty response)");
            console.log("========================================");
        }
    } catch (error: any) {
        console.error("\nTest failed!");
        console.error(error.message || error);
        process.exit(1);
    }
}

runTest(
    "onnx-community/SmolLM2-360M-Instruct-ONNX",
    new Array(5).fill([
        {
            role: "system",
            content: [{ text: "You are a helpful assistant." }],
        },
        { role: "user", content: [{ text: "Hello!" }] },
        {
            role: "model",
            content: [{ text: "Hi! How can I help?" }],
        },
        { role: "user", content: [{ text: "Who are you?" }] },
    ]),
);
