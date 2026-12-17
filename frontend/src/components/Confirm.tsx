import { useEffect, useRef } from "react";

/** In-app confirmation. The native dialog element keeps focus inside and closes on Escape. */
export default function Confirm({ title, detail, action, onConfirm, onCancel }: {
  title: string; detail: string; action: string; onConfirm: () => void; onCancel: () => void;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const element = dialog.current;
    element?.showModal();
    return () => element?.close();
  }, []);

  return (
    <dialog ref={dialog} className="modal" aria-labelledby="confirm-title" aria-describedby="confirm-detail"
      onCancel={(event) => { event.preventDefault(); onCancel(); }}
      onClick={(event) => { if (event.target === dialog.current) onCancel(); }}>
      <div className="modal-body">
        <h2 id="confirm-title">{title}</h2>
        <p id="confirm-detail" className="muted">{detail}</p>
        <div className="actions">
          {/* Cancel comes first, so it has focus and Enter does not delete by accident. */}
          <button className="secondary" autoFocus onClick={onCancel}>Cancel</button>
          <button className="danger" onClick={onConfirm}>{action}</button>
        </div>
      </div>
    </dialog>
  );
}
