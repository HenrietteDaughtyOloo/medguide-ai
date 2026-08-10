"""
Advanced Medical AI Agent with reasoning, tools, and context management.
Implements agentic patterns for intelligent medical Q&A.
"""
import os
from typing import List, Dict, Any, Optional
from google import genai
from google.genai import types
from app.config import get_settings, get_api_key
from app.services.vector_store import get_vector_store
from app.services.embedding_service import get_embedding_service


class MedicalAgent:
    """
    Agentic AI system for medical question answering.
    
    Features:
    - Context-aware reasoning
    - Multi-step query decomposition
    - Safety checks and red flag detection
    - Source attribution and confidence scoring
    - Conversation memory
    """
    
    def __init__(self):
        self.settings = get_settings()
        self.api_key = get_api_key("gemini")
        self.client = genai.Client(api_key=self.api_key)
        self.model = self.settings.llm_model
        self.vector_store = get_vector_store()
        self.conversation_history: List[Dict[str, str]] = []
        
        # System prompt for medical agent
        self.system_prompt = """You are MedGuide AI, an expert medical information assistant specializing in medication side effects, drug interactions, and patient safety.

Your capabilities:
- Provide accurate, evidence-based information about medications
- Identify potential drug interactions and contraindications
- Explain side effects in clear, patient-friendly language
- Recognize emergency situations and advise immediate medical attention

Guidelines:
1. SAFETY FIRST: If symptoms suggest a medical emergency, immediately advise calling emergency services
2. Be accurate and cite sources from the medical literature provided
3. Use clear, non-technical language for patients while maintaining medical accuracy
4. Always include relevant warnings and precautions
5. Acknowledge limitations and recommend consulting healthcare providers for medical decisions
6. Never diagnose conditions or prescribe treatments

When you receive context from medical documents, use it to provide detailed, accurate answers while maintaining patient safety as the top priority."""
    
    def _check_safety_red_flags(self, query: str) -> Optional[Dict[str, Any]]:
        """
        Check for emergency medical situations requiring immediate attention.
        
        Returns:
            Dict with emergency info if red flags detected, None otherwise
        """
        if not self.settings.enable_safety_check:
            return None
        
        query_lower = query.lower()
        detected_flags = []
        
        for flag in self.settings.red_flag_keywords:
            if flag.lower() in query_lower:
                detected_flags.append(flag)
        
        if detected_flags:
            return {
                "is_emergency": True,
                "detected_flags": detected_flags,
                "message": (
                    "⚠️ EMERGENCY ALERT ⚠️\n\n"
                    f"Your message contains symptoms that may indicate a medical emergency: {', '.join(detected_flags)}.\n\n"
                    "Please take immediate action:\n"
                    "• Call emergency services (911 in US) immediately\n"
                    "• Do not wait or seek online advice\n"
                    "• If experiencing severe allergic reaction, use EpiPen if available\n"
                    "• Have someone stay with the affected person\n\n"
                    "This is a potentially life-threatening situation requiring immediate professional medical care."
                )
            }
        
        return None
    
    def _decompose_query(self, query: str) -> List[str]:
        """
        Break down complex queries into simpler sub-queries.
        
        Args:
            query: User's question
            
        Returns:
            List of sub-queries
        """
        # Use LLM to decompose complex queries
        decomposition_prompt = f"""Given this medical question, break it down into 1-3 simpler, focused sub-questions that would help answer it completely.

Question: {query}

Provide sub-questions as a numbered list. If the question is already simple and focused, just return it as a single item.

Sub-questions:"""
        
        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=decomposition_prompt,
                config=types.GenerateContentConfig(
                    temperature=0.3,
                    max_output_tokens=500
                )
            )
            
            text = response.text.strip()
            
            # Parse numbered list
            sub_queries = []
            for line in text.split('\n'):
                line = line.strip()
                # Match patterns like "1. " or "1) " or "- "
                if line and (line[0].isdigit() or line.startswith('-')):
                    # Remove numbering
                    clean_line = line.lstrip('0123456789.-) ').strip()
                    if clean_line:
                        sub_queries.append(clean_line)
            
            # Fallback to original query if parsing fails
            if not sub_queries:
                sub_queries = [query]
            
            return sub_queries
            
        except Exception as e:
            print(f"Error decomposing query: {e}")
            return [query]
    
    def _retrieve_context(
        self,
        query: str,
        top_k: int = 5,
        use_reranking: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Retrieve relevant context from vector store.
        
        Args:
            query: Search query
            top_k: Number of documents to retrieve
            use_reranking: Whether to use re-ranking
            
        Returns:
            Retrieved documents with metadata
        """
        if use_reranking:
            return self.vector_store.retrieve_with_reranking(query, top_k=top_k)
        else:
            return self.vector_store.retrieve(query, top_k=top_k)
    
    def _build_context_string(self, retrieved_docs: List[Dict[str, Any]]) -> str:
        """Build formatted context string from retrieved documents"""
        if not retrieved_docs:
            return "No relevant information found in the medical database."
        
        context_parts = []
        for i, doc in enumerate(retrieved_docs, 1):
            medication = doc.get("medication_name", "Unknown")
            section = doc.get("section", "general")
            similarity = doc.get("similarity", 0.0)
            
            context_parts.append(
                f"[Source {i}: {medication} - {section}] (Relevance: {similarity:.2f})\n{doc['text']}"
            )
        
        return "\n\n---\n\n".join(context_parts)
    
    def _generate_answer(
        self,
        query: str,
        context: str,
        conversation_context: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Generate answer using LLM with context and reasoning.
        
        Args:
            query: User question
            context: Retrieved medical context
            conversation_context: Previous conversation context
            
        Returns:
            Dict with answer, confidence, and metadata
        """
        # Build the prompt
        prompt_parts = [self.system_prompt, "\n\n"]
        
        if conversation_context:
            prompt_parts.append(f"Previous conversation context:\n{conversation_context}\n\n")
        
        prompt_parts.extend([
            "Medical Information Sources:\n",
            context,
            "\n\n---\n\n",
            f"Patient Question: {query}\n\n",
            "Please provide a comprehensive answer based on the medical information above. ",
            "Include specific details from the sources, mention any warnings or precautions, ",
            "and clearly indicate if the patient should consult a healthcare provider. ",
            "Format your response in a clear, patient-friendly way.\n\n",
            "Answer:"
        ])
        
        prompt = "".join(prompt_parts)
        
        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=self.settings.llm_temperature,
                    max_output_tokens=self.settings.llm_max_tokens
                )
            )
            
            answer_text = response.text.strip()
            
            # Calculate confidence based on context quality
            avg_similarity = sum(d.get("similarity", 0) for d in context) / len(context) if context else 0
            confidence = "high" if avg_similarity > 0.8 else "medium" if avg_similarity > 0.6 else "low"
            
            return {
                "answer": answer_text,
                "confidence": confidence,
                "model": self.model,
                "success": True
            }
            
        except Exception as e:
            print(f"Error generating answer: {e}")
            return {
                "answer": "I apologize, but I encountered an error generating a response. Please try rephrasing your question or consult a healthcare provider.",
                "confidence": "low",
                "error": str(e),
                "success": False
            }
    
    def answer_question(
        self,
        query: str,
        use_decomposition: bool = False,
        conversation_history: Optional[List[Dict[str, str]]] = None
    ) -> Dict[str, Any]:
        """
        Main method to answer a medical question using agentic reasoning.
        
        Args:
            query: User's question
            use_decomposition: Whether to decompose complex queries
            conversation_history: Previous conversation turns
            
        Returns:
            Complete response with answer, sources, and metadata
        """
        # Step 1: Safety check
        emergency = self._check_safety_red_flags(query)
        if emergency:
            return {
                "answer": emergency["message"],
                "is_emergency": True,
                "detected_flags": emergency["detected_flags"],
                "sources": [],
                "confidence": "high",
                "query": query
            }
        
        # Step 2: Query decomposition (optional)
        if use_decomposition and len(query.split()) > 10:
            sub_queries = self._decompose_query(query)
            print(f"Decomposed into {len(sub_queries)} sub-queries: {sub_queries}")
        else:
            sub_queries = [query]
        
        # Step 3: Retrieve context for each sub-query
        all_retrieved_docs = []
        seen_ids = set()
        
        for sub_query in sub_queries:
            docs = self._retrieve_context(sub_query, top_k=3)
            for doc in docs:
                if doc["id"] not in seen_ids:
                    all_retrieved_docs.append(doc)
                    seen_ids.add(doc["id"])
        
        # Take top K unique documents
        all_retrieved_docs.sort(key=lambda x: x.get("similarity", 0), reverse=True)
        retrieved_docs = all_retrieved_docs[:self.settings.retrieval_top_k]
        
        # Step 4: Build context
        context = self._build_context_string(retrieved_docs)
        
        # Step 5: Build conversation context
        conv_context = None
        if conversation_history:
            conv_parts = []
            for turn in conversation_history[-3:]:  # Last 3 turns
                conv_parts.append(f"User: {turn.get('query', '')}\nAssistant: {turn.get('answer', '')}")
            conv_context = "\n\n".join(conv_parts)
        
        # Step 6: Generate answer
        result = self._generate_answer(query, context, conv_context)
        
        # Step 7: Compile response
        response = {
            "answer": result["answer"],
            "confidence": result["confidence"],
            "sources": [
                {
                    "id": doc["id"],
                    "medication": doc.get("medication_name", "Unknown"),
                    "section": doc.get("section", "general"),
                    "text": doc["text"][:200] + "..." if len(doc["text"]) > 200 else doc["text"],
                    "similarity": round(doc.get("similarity", 0), 3)
                }
                for doc in retrieved_docs
            ],
            "is_emergency": False,
            "query": query,
            "sub_queries": sub_queries if len(sub_queries) > 1 else None,
            "model": self.model
        }
        
        return response


# Singleton instance
_medical_agent: Optional[MedicalAgent] = None


def get_medical_agent() -> MedicalAgent:
    """Get or create singleton medical agent instance"""
    global _medical_agent
    if _medical_agent is None:
        _medical_agent = MedicalAgent()
    return _medical_agent
