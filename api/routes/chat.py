"""
chat endpoints
"""

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from typing import AsyncIterator
import json

from api.models.schemas import ChatRequest, ChatResponse, StreamChunk, SourceDocument
from api.dependencies import get_rag_chain

router = APIRouter(prefix="/chat", tags=["chat"])


@router.post("", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """chat endpoint with rag"""
    try:
        rag_chain = get_rag_chain()
        
        # convert conversation history to dict format
        conversation_history = None
        print(f"DEBUG: request.conversation_history = {request.conversation_history}")
        print(f"DEBUG: type = {type(request.conversation_history)}")
        print(f"DEBUG: len = {len(request.conversation_history) if request.conversation_history else 0}")
        
        if request.conversation_history and len(request.conversation_history) > 0:
            # take only last 2 pairs
            recent_history = request.conversation_history[-2:] if len(request.conversation_history) > 2 else request.conversation_history
            conversation_history = [
                {"question": msg.question, "answer": msg.answer}
                for msg in recent_history
            ]
            print(f"Conversation history received: {len(recent_history)} pairs")
            for i, msg in enumerate(recent_history, 1):
                print(f"  Pair {i}: Q={msg.question[:50]}... A={msg.answer[:50]}...")
        else:
            print("No conversation history provided")
        
        # call rag chain
        result = rag_chain.invoke(
            question=request.question,
            top_k=request.top_k,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
            conversation_history=conversation_history
        )
        
        # format sources
        sources = [
            SourceDocument(
                id=doc.get("id", ""),
                text=doc.get("text", ""),
                source=doc.get("source", ""),
                score=doc.get("score"),
                rank=doc.get("rank"),
                chunk_index=doc.get("chunk_index")
            )
            for doc in result.get("sources", [])
        ]
        
        return ChatResponse(
            answer=result.get("answer", ""),
            sources=sources,
            metadata=result.get("metadata", {})
        )
        
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error processing chat request: {str(e)}"
        )


@router.post("/stream")
async def chat_stream(request: ChatRequest):
    """streaming chat endpoint"""
    try:
        rag_chain = get_rag_chain()
        
        async def generate_stream() -> AsyncIterator[str]:
            """generate streaming response"""
            try:
                # convert conversation history to dict format
                conversation_history = None
                print(f"DEBUG (streaming): request.conversation_history = {request.conversation_history}")
                print(f"DEBUG (streaming): type = {type(request.conversation_history)}")
                print(f"DEBUG (streaming): len = {len(request.conversation_history) if request.conversation_history else 0}")
                
                if request.conversation_history and len(request.conversation_history) > 0:
                    # take only last 2 pairs
                    recent_history = request.conversation_history[-2:] if len(request.conversation_history) > 2 else request.conversation_history
                    conversation_history = [
                        {"question": msg.question, "answer": msg.answer}
                        for msg in recent_history
                    ]
                    print(f"Conversation history received (streaming): {len(recent_history)} pairs")
                    for i, msg in enumerate(recent_history, 1):
                        print(f"  Pair {i}: Q={msg.question[:50]}... A={msg.answer[:50]}...")
                else:
                    print("No conversation history provided (streaming)")
                
                for chunk in rag_chain.stream(
                    question=request.question,
                    top_k=request.top_k,
                    temperature=request.temperature,
                    max_tokens=request.max_tokens,
                    conversation_history=conversation_history
                ):
                    # format chunk as json
                    chunk_data = StreamChunk(
                        type=chunk.get("type", "answer"),
                        content=chunk.get("content", ""),
                        done=chunk.get("done", False),
                        metadata=chunk.get("metadata")
                    )
                    
                    yield f"data: {chunk_data.model_dump_json()}\n\n"
                    
                    if chunk.get("done", False):
                        break
                        
            except Exception as e:
                error_chunk = StreamChunk(
                    type="error",
                    content=f"Error: {str(e)}",
                    done=True
                )
                yield f"data: {error_chunk.model_dump_json()}\n\n"
        
        return StreamingResponse(
            generate_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
            }
        )
        
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error processing streaming chat request: {str(e)}"
        )

