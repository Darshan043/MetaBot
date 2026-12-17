import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

/**
 * The reply is model output that may quote ad copy, so it must not be able to load
 * remote images or send the reader to a link.
 */
export default function Markdown({ text }: { text: string }) {
  return (
    <ReactMarkdown
      remarkPlugins={[remarkGfm]}
      components={{
        img: () => null,
        a: ({ children }) => <span>{children}</span>,
        table: ({ children }) => <div className="table-wrap"><table>{children}</table></div>,
      }}
    >
      {text}
    </ReactMarkdown>
  );
}
