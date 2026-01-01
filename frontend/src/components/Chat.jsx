import React, { useState, useRef, useEffect } from 'react';
import { chatStream } from '../services/api';
import Message from './Message';
import Loading from './Loading';
import './Chat.css';

/**
 * Main Chat component
 */
export default function Chat({ messages, onNewMessage, isLoading }) {
  const [input, setInput] = useState('');
  const [isStreaming, setIsStreaming] = useState(false);
  const [streamingAnswer, setStreamingAnswer] = useState('');
  const [streamingSources, setStreamingSources] = useState(null);
  const messagesEndRef = useRef(null);
  const inputRef = useRef(null);

  const scrollToBottom = () => {
    // only scroll if not currently streaming
    if (!isStreaming) {
      messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
    }
  };

  useEffect(() => {
    // only auto-scroll when streaming is done
    if (!isStreaming) {
      scrollToBottom();
    }
  }, [messages]);

  const handleSubmit = async (e) => {
    e.preventDefault();
    
    if (!input.trim() || isLoading || isStreaming) {
      return;
    }

    const question = input.trim();
    setInput('');
    
    // Extract conversation history from messages (only last 2 pairs, question-answer only)
    const conversationHistory = [];
    const validMessages = messages.filter(msg => 
      msg.type === 'user' || (msg.type === 'assistant' && msg.content && msg.content.answer)
    );
    
    // Get last 2 pairs (user-assistant pairs)
    let pairCount = 0;
    for (let i = validMessages.length - 1; i >= 0 && pairCount < 2; i--) {
      const msg = validMessages[i];
      if (msg.type === 'assistant' && msg.content && msg.content.answer) {
        // Find the previous user message
        if (i > 0 && validMessages[i - 1].type === 'user') {
          conversationHistory.unshift({
            question: validMessages[i - 1].content,
            answer: msg.content.answer,
          });
          pairCount++;
          i--; // Skip the user message we just used
        }
      }
    }
    
    // Add user message
    onNewMessage({
      type: 'user',
      content: question,
    });

    setIsStreaming(true);
    setStreamingAnswer('');
    setStreamingSources(null);

    try {
      let fullAnswer = '';
      let sources = null;

      await chatStream(
        question,
        { top_k: 10, temperature: 0.7 },
        conversationHistory,
        (chunk) => {
          if (chunk.type === 'sources') {
            setStreamingSources(chunk.content);
            sources = chunk.content;
          } else if (chunk.type === 'answer') {
            if (chunk.content) {
              fullAnswer += chunk.content;
              setStreamingAnswer(fullAnswer);
            }
            if (chunk.done) {
              setIsStreaming(false);
              onNewMessage({
                type: 'assistant',
                content: {
                  answer: fullAnswer,
                  sources: sources,
                },
              });
              setStreamingAnswer('');
              setStreamingSources(null);
            }
          } else if (chunk.type === 'error') {
            setIsStreaming(false);
            onNewMessage({
              type: 'assistant',
              content: {
                answer: `Lỗi: ${chunk.content}`,
                sources: [],
              },
            });
            setStreamingAnswer('');
            setStreamingSources(null);
          }
        }
      );
    } catch (error) {
      setIsStreaming(false);
      onNewMessage({
        type: 'assistant',
        content: {
          answer: `Lỗi khi kết nối với server: ${error.message}`,
          sources: [],
        },
      });
      setStreamingAnswer('');
      setStreamingSources(null);
    }
  };

  return (
    <div className="chat-container">
      <div className="chat-messages">
        {messages.map((msg, index) => (
          <Message
            key={index}
            message={msg.type === 'user' ? msg.content : msg.content}
            isUser={msg.type === 'user'}
          />
        ))}
        
        {isStreaming && (
          <div className="streaming-message">
            <Message
              message={{
                answer: streamingAnswer || '',
                sources: streamingSources,
              }}
              isUser={false}
            />
            {streamingAnswer && (
              <div className="streaming-indicator">●</div>
            )}
          </div>
        )}
        
        <div ref={messagesEndRef} />
      </div>

      <form className="chat-input-form" onSubmit={handleSubmit}>
        <input
          ref={inputRef}
          type="text"
          className="chat-input"
          placeholder="Nhập câu hỏi về pháp luật Việt Nam..."
          value={input}
          onChange={(e) => setInput(e.target.value)}
          disabled={isLoading || isStreaming}
        />
        <button
          type="submit"
          className="chat-submit"
          disabled={!input.trim() || isLoading || isStreaming}
        >
          Gửi
        </button>
      </form>
    </div>
  );
}

