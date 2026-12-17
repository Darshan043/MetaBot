import { useEffect, useRef, useState } from "react";
import { assetUrl, type PostedAd, type PostedFile } from "../api";
import { money, num, pct } from "../format";
import { Thumb } from "../pages/Bot";

const FIRST = 12;

/** A file at full size. A video plays only when Meta handed over the video itself. */
function Media({ file, label, play }: { file: PostedFile; label: string; play?: boolean }) {
  if (file.kind === "video" && !file.thumbnail_only) {
    return <video src={assetUrl(file.asset_id)} controls={play} muted={!play} preload="metadata" aria-label={label} />;
  }
  return <img src={assetUrl(file.asset_id)} alt={label} loading="lazy" />;
}

const kindOf = (ad: PostedAd) => {
  if (ad.files.length > 1) return `${ad.files.length} files`;
  return ad.files[0]?.kind === "video" ? "▶ Video" : "Image";
};

export default function Gallery({ ads, currency }: { ads: PostedAd[]; currency: string | null }) {
  const [all, setAll] = useState(false);
  const [open, setOpen] = useState<PostedAd | null>(null);
  if (ads.length === 0) return null;
  return (
    <section className="block">
      <h2>Posted ads</h2>
      <p className="muted small">Ads that ran in this period, highest spend first. Open one to see it larger.</p>
      <ul className="gallery">
        {(all ? ads : ads.slice(0, FIRST)).map((ad) => (
          <li key={ad.ad_id}>
            <button className="post" onClick={() => setOpen(ad)}>
              <span className="frame">
                {ad.files.length ? (
                  <>
                    <Media file={ad.files[0]} label="" />
                    <span className="kind">{kindOf(ad)}</span>
                  </>
                ) : (
                  <span className="none-yet muted small">No picture saved for this ad</span>
                )}
              </span>
              <span className="name">{ad.label}</span>
              <span className="muted small">
                {money(ad.spend, currency)} spent · {num(ad.conversions)} conv.
                {ad.cpl != null && ` · ${money(ad.cpl, currency)} each`}
              </span>
            </button>
          </li>
        ))}
      </ul>
      {ads.length > FIRST && (
        <button className="link" onClick={() => setAll(!all)}>{all ? "Show fewer" : `Show all ${ads.length} ads`}</button>
      )}
      {open && <Viewer ad={open} currency={currency} onClose={() => setOpen(null)} />}
    </section>
  );
}

function Viewer({ ad, currency, onClose }: { ad: PostedAd; currency: string | null; onClose: () => void }) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [index, setIndex] = useState(0);
  useEffect(() => {
    const element = dialog.current;
    element?.showModal();
    return () => element?.close();
  }, []);
  const file = ad.files[index];
  const figures: [string, string][] = [
    ["Spend", money(ad.spend, currency)], ["Impressions", num(ad.impressions)], ["Clicks", num(ad.clicks)],
    ["CTR", pct(ad.ctr)], ["Conversions", num(ad.conversions)], ["Cost per conversion", money(ad.cpl, currency)],
    ["Hook rate", pct(ad.hook_rate)],
  ];
  return (
    <dialog ref={dialog} className="modal viewer" aria-labelledby="viewer-title"
      onCancel={(event) => { event.preventDefault(); onClose(); }}
      onClick={(event) => { if (event.target === dialog.current) onClose(); }}>
      <div className="viewer-body">
        <div className="stage">
          {file ? <Media key={file.asset_id} file={file} label={ad.label} play />
            : <p className="muted">No picture saved for this ad.</p>}
          {file?.kind === "video" && file.thumbnail_only && (
            <p className="muted small">This is the video's thumbnail. Meta did not provide the video file.</p>
          )}
          {ad.files.length > 1 && (
            <div className="strip">
              {ad.files.map((f, i) => (
                <button key={f.asset_id} aria-pressed={i === index} aria-label={`File ${i + 1}`}
                  onClick={() => setIndex(i)}><Thumb id={f.asset_id} /></button>
              ))}
            </div>
          )}
        </div>
        <div>
          <h2 id="viewer-title">{ad.label}</h2>
          {ad.headline && <p><strong>{ad.headline}</strong></p>}
          {ad.body && <p className="copy-text small">{ad.body}</p>}
          <dl className="small">
            {figures.map(([name, value]) => (
              <div key={name} style={{ display: "contents" }}><dt>{name}</dt><dd>{value}</dd></div>
            ))}
          </dl>
          {ad.files.length > 1 && (
            <p className="muted small">Figures are for the whole ad. Meta does not split them by file here.</p>
          )}
          <button className="secondary" autoFocus onClick={onClose}>Close</button>
        </div>
      </div>
    </dialog>
  );
}
