import { createAnthropic } from "@ai-sdk/anthropic";
import { createOpenAI } from "@ai-sdk/openai";
import { embed, embedMany } from "ai";
import type { Env } from "../config/env.js";

export type Models = ReturnType<typeof createModels>;

/**
 * Obrolan dan penyusunan CV memakai Claude lewat API Anthropic langsung. Embedding memakai OpenAI
 * (text-embedding-3-small, 1536 dimensi) karena Anthropic tidak menyediakan model embedding.
 * `chat` menerima argumen "low" | "none" agar pemanggil lama tidak berubah; Claude dipanggil tanpa
 * extended thinking, jadi argumen itu tidak dipakai.
 */
export function createModels(env: Env) {
  const anthropic = createAnthropic({ apiKey: env.ANTHROPIC_API_KEY });
  const openai = env.OPENAI_API_KEY ? createOpenAI({ apiKey: env.OPENAI_API_KEY }) : null;

  const chat = (_effort: "low" | "none" = "low") => anthropic(env.ANTHROPIC_MODEL);

  const embeddingModel = () => {
    if (!openai) throw new Error("OPENAI_API_KEY wajib diisi untuk embedding");
    return openai.embedding(env.OPENAI_EMBEDDING_MODEL);
  };

  return {
    chat,
    async embed(text: string) {
      const { embedding } = await embed({ model: embeddingModel(), value: text.slice(0, 8000) });
      return embedding;
    },
    async embedMany(texts: string[]) {
      const { embeddings } = await embedMany({
        model: embeddingModel(),
        values: texts.map((text) => text.slice(0, 8000)),
      });
      return embeddings;
    },
  };
}
