const functions = require("firebase-functions");
const admin = require("firebase-admin");
const { getStorage } = require("firebase-admin/storage");
const { DocumentProcessorServiceClient } = require("@google-cloud/documentai").v1;
const { Pinecone } = require("@pinecone-database/pinecone");
const cors = require("cors")({ origin: true });
const { GoogleGenerativeAI } = require("@google/generative-ai");
const { PDFDocument } = require("pdf-lib");

admin.initializeApp();

// --- Configuration ---
const PROJECT_ID = process.env.GCLOUD_PROJECT;
const FUNCTIONS_REGION = "asia-south1";

const DOCUMENT_AI_PROCESSOR_ID = functions.config().documentai.processor_id;
const DOCUMENT_AI_PROCESSOR_LOCATION = functions.config().documentai.processor_location;
const PINECONE_API_KEY = functions.config().pinecone.api_key;
const PINECONE_INDEX_NAME = functions.config().pinecone.index_name;
const GEMINI_API_KEY = functions.config().gemini.api_key;

// --- Client Initializations ---
const documentAiClient = new DocumentProcessorServiceClient();
const storageClient = getStorage().bucket();

const pinecone = new Pinecone({ apiKey: PINECONE_API_KEY });
const pineconeIndex = pinecone.Index(PINECONE_INDEX_NAME);

const genAI = new GoogleGenerativeAI(GEMINI_API_KEY);
const embeddingModel = genAI.getGenerativeModel({ model: "text-embedding-004" });
const generativeModel = genAI.getGenerativeModel({ model: "gemini-1.5-pro" });


// --- HELPER FUNCTIONS ---

async function processPdfBufferToText(pdfBuffer) {
  const processorPath = documentAiClient.processorPath(
    PROJECT_ID,
    DOCUMENT_AI_PROCESSOR_LOCATION,
    DOCUMENT_AI_PROCESSOR_ID,
  );
  const pdfDoc = await PDFDocument.load(pdfBuffer);
  const totalPages = pdfDoc.getPageCount();
  const chunkSize = 15;
  console.log(`Processing PDF with ${totalPages} pages in ${chunkSize}-page chunks.`);

  const processingPromises = [];
  for (let i = 0; i < totalPages; i += chunkSize) {
    const endPage = Math.min(i + chunkSize, totalPages);
    const promise = (async () => {
        const chunkPdf = await PDFDocument.create();
        const copiedPages = await chunkPdf.copyPages(pdfDoc, Array.from({length: endPage - i}, (_, k) => i + k));
        copiedPages.forEach((page) => chunkPdf.addPage(page));
        const chunkPdfBytes = await chunkPdf.save();
        const [result] = await documentAiClient.processDocument({
            name: processorPath,
            rawDocument: { content: Buffer.from(chunkPdfBytes), mimeType: "application/pdf" },
        });
        return result.document.text;
    })();
    processingPromises.push(promise);
  }
  const textSnippets = await Promise.all(processingPromises);
  return textSnippets.join("\n");
}

function chunkText(text) {
    const paragraphs = text.split(/\n\s*\n/);
    const chunks = [];
    const maxChunkSize = 2000;

    for (const p of paragraphs) {
        if (p.trim().length === 0) continue;

        if (p.length <= maxChunkSize) {
            chunks.push(p.trim());
        } else {
            const sentences = p.match(/[^.!?]+[.!?]+/g) || [p];
            let currentChunk = "";
            for (const s of sentences) {
                if ((currentChunk + s).length > maxChunkSize) {
                    chunks.push(currentChunk.trim());
                    currentChunk = s;
                } else {
                    currentChunk += " " + s;
                }
            }
            if (currentChunk.trim().length > 0) {
                chunks.push(currentChunk.trim());
            }
        }
    }
    console.log(`Chunked text into ${chunks.length} pieces.`);
    return chunks;
}

async function embedAndStoreChunks(textContent, filename, docId) {
  const textChunks = chunkText(textContent);
  const embeddingPromises = textChunks.map(chunk => embeddingModel.embedContent(chunk));
  const embeddingResults = await Promise.all(embeddingPromises);

  const vectorsToUpsert = embeddingResults.map((result, i) => ({
      id: `${docId}-chunk-${i}`,
      values: result.embedding.values,
      metadata: { documentId: docId, filename: filename, chunkIndex: i, fullChunkText: textChunks[i] },
  }));

  if (vectorsToUpsert.length > 0) {
    const batchSize = 100;
    const upsertPromises = [];
    for (let i = 0; i < vectorsToUpsert.length; i += batchSize) {
        const batch = vectorsToUpsert.slice(i, i + batchSize);
        upsertPromises.push(pineconeIndex.upsert(batch));
    }
    await Promise.all(upsertPromises);
    console.log(`Successfully upserted all chunks for docId: ${docId}.`);
  }
}

// --- NEW REUSABLE RAG FUNCTION ---
async function performRAGQuery(question, promptTemplate) {
    try {
        console.log(`Performing RAG query for: "${question}"`);
        const embeddingResult = await embeddingModel.embedContent(question);
        
        const queryResult = await pineconeIndex.query({
            vector: embeddingResult.embedding.values,
            topK: 5,
            includeMetadata: true,
        });

        const uniqueChunks = {};
        for (const match of queryResult.matches) {
            uniqueChunks[match.id] = match.metadata.fullChunkText;
        }
        
        const context = Object.values(uniqueChunks).join("\n---\n");
        console.log("Retrieved Context Length:", context.length);

        const finalPrompt = promptTemplate
            .replace('{context}', context)
            .replace('{question}', question);

        const result = await generativeModel.generateContent(finalPrompt);
        return result.response.text();

    } catch (ragError) {
        console.error(`Error during RAG for question "${question}":`, ragError);
        return `Error: Could not process question using the document knowledge base.`;
    }
}

async function getProductAnalysis(productDescription) {
    // This mode remains a direct call to Gemini's general knowledge
    try {
        const prompt = `
            ROLE: You are an expert ecological product analyst...
            PRODUCT DESCRIPTION: "${productDescription}"
            ...
        `;
        const result = await generativeModel.generateContent(prompt);
        return result.response.text();
    } catch (error) {
        console.error("Error during product analysis:", error);
        return "Error: Could not perform product analysis.";
    }
}

// --- RAG-ENABLED FUNCTIONS ---
async function getAnswerForQuestion(question) {
    const isGreeting = /^(hi|hello|hey|how are you)\b/i.test(question.trim());
    if (isGreeting) {
      return "Hello! I'm your sustainability research assistant. How can I help you today?";
    }
    
    const promptTemplate = `
        ROLE: You are a high-precision Q&A system.
        INSTRUCTIONS:
        1. Answer the user's QUESTION using ONLY the provided CONTEXT.
        2. Quote directly from the context whenever possible.
        3. If the context does not contain the answer, you MUST respond with: "Information not available in the provided documents."
        
        CONTEXT:
        ---
        {context}
        ---
        
        QUESTION: {question}
        
        PRECISE ANSWER:
    `;
    return performRAGQuery(question, promptTemplate);
}

async function getYieldPrediction(farmParams) {
    const promptTemplate = `
        ROLE: You are an advanced AI model specializing in agricultural yield prediction, using provided documents as your primary knowledge source.

        TASK: Analyze the user's provided farm parameters. Base your analysis primarily on the provided CONTEXT from internal documents (case studies, reports, data sheets). Use your general knowledge ONLY to supplement or contextualize the information found in the documents.

        CONTEXT:
        ---
        {context}
        ---

        USER'S FARM PARAMETERS: {question}

        INSTRUCTIONS:
        1.  **Acknowledge Input & Context:** Briefly summarize the user's parameters and state that you are analyzing them based on the provided documents.
        2.  **Analyze Key Factors (Grounded in Context):** Discuss how factors like weather, soil, and potential challenges influence the yield, referencing the CONTEXT. If the context has specific data for the user's location or crop, prioritize it.
        3.  **AI-Driven Recommendations (Grounded in Context):** Suggest actionable steps, connecting them to successful strategies or data mentioned in the CONTEXT.
        4.  **Qualitative Yield Forecast:** Provide a summary forecast (e.g., "Based on similar case studies in the documents, the potential yield is high.").
        5.  **No Information Clause:** If the provided documents do not contain relevant information for the user's query, state that you cannot provide a detailed analysis based on the available data.
        
        YIELD ANALYSIS:
    `;
    return performRAGQuery(farmParams, promptTemplate);
}


// --- Main Cloud Functions ---

exports.processDocument = functions
  .runWith({ timeoutSeconds: 540, memory: "2GB" })
  .region(FUNCTIONS_REGION)
  .storage.object()
  .onFinalize(async (object) => {
    // PDF ingestion logic remains unchanged...
  });

exports.sustainabilityAdvisor = functions.runWith({ timeoutSeconds: 60, memory: "1GB" }).region(FUNCTIONS_REGION).https.onRequest((req, res) => {
    cors(req, res, async () => {
        if (req.method !== "POST") {
            return res.status(405).json({ error: "Method Not Allowed" });
        }
        
        const { questions, mode } = req.body;
        
        if (!questions || !Array.isArray(questions) || questions.length === 0) {
            return res.status(400).json({ error: "Questions array is required." });
        }
        
        const question = questions[0];

        try {
            let answer;
            if (mode === 'product_analysis') {
                console.log(`--- Running Product Analysis for: "${question}" ---`);
                answer = await getProductAnalysis(question);
            } else if (mode === 'yield_production') {
                console.log(`--- Running RAG Yield Production for: "${question}" ---`);
                answer = await getYieldPrediction(question);
            } else {
                console.log(`--- Running RAG Chatbot for: "${question}" ---`);
                answer = await getAnswerForQuestion(question);
            }
            
            return res.status(200).json({ answers: [answer] });

        } catch (error) {
            console.error("Error during processing:", error);
            const errorMessage = `Error: An unexpected error occurred.`;
            return res.status(500).json({ answers: [errorMessage] });
        }
    });
});

