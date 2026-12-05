import { useEffect, useRef, useState } from 'react'

import { cn } from '@/lib/utils'

// A model / endpoint / reference used by a screen, for the "Models & endpoints"
// section. `kind` renders as a small tag; omit for plain references.
export type InfoModel = {
  name: string
  kind?: 'endpoint' | 'in-process'
  purpose: string
  io: string // "input → output"
}

// Fixed, screen-agnostic content schema (5 sections). Any empty list/field is
// hidden so simple screens stay short.
export type ScreenInfo = {
  whatItDoes: string
  howItWorks: string[]
  provide: string[]
  get: string[]
  models: InfoModel[]
  runtime: string[]
}

function Section({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <div className="space-y-1">
      <div className="text-[10px] font-semibold uppercase tracking-wide text-muted-foreground">
        {title}
      </div>
      {children}
    </div>
  )
}

/**
 * Click the "i" button beside a screen title to open a compact popover that
 * explains the screen in a fixed structure: What it does · How it works ·
 * Inputs → Outputs · Models & endpoints · Runtime & tips.
 */
export function InfoPopover({ title, info }: { title: string; info: ScreenInfo }) {
  const [open, setOpen] = useState(false)
  const ref = useRef<HTMLSpanElement | null>(null)

  useEffect(() => {
    if (!open) return
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setOpen(false)
    }
    const onClick = (e: MouseEvent) => {
      if (ref.current && !ref.current.contains(e.target as Node)) setOpen(false)
    }
    document.addEventListener('keydown', onKey)
    document.addEventListener('mousedown', onClick)
    return () => {
      document.removeEventListener('keydown', onKey)
      document.removeEventListener('mousedown', onClick)
    }
  }, [open])

  return (
    <span ref={ref} className="relative inline-flex align-middle">
      <button
        type="button"
        aria-label={`About ${title}`}
        title="What does this screen do?"
        onClick={() => setOpen((o) => !o)}
        className={cn(
          'inline-flex h-[18px] w-[18px] items-center justify-center rounded-full border text-[12px] font-bold leading-none transition-colors',
          open
            ? 'border-[#2563eb] bg-[#2563eb] text-white dark:border-[#60a5fa] dark:bg-[#60a5fa] dark:text-[#0a0f1c]'
            : 'border-[#2563eb]/60 text-[#2563eb] hover:bg-[#2563eb]/10 dark:border-[#60a5fa]/70 dark:text-[#60a5fa] dark:hover:bg-[#60a5fa]/15',
        )}
      >
        i
      </button>

      {open && (
        <div
          role="dialog"
          aria-label={`${title} — details`}
          className="absolute left-0 top-full z-50 mt-2 max-h-[72vh] w-[min(92vw,34rem)] space-y-3 overflow-auto rounded-lg border border-border bg-card p-4 text-xs shadow-xl"
        >
          <div className="flex items-start justify-between gap-2">
            <div className="text-sm font-semibold">{title}</div>
            <button
              type="button"
              onClick={() => setOpen(false)}
              className="rounded border border-border px-1.5 py-0.5 text-[10px] text-muted-foreground hover:bg-muted"
            >
              Close
            </button>
          </div>

          {info.whatItDoes && (
            <Section title="What it does">
              <p className="leading-snug text-foreground">{info.whatItDoes}</p>
            </Section>
          )}

          {info.howItWorks.length > 0 && (
            <Section title="How it works">
              <ol className="list-decimal space-y-0.5 pl-4 leading-snug">
                {info.howItWorks.map((s, i) => (
                  <li key={i}>{s}</li>
                ))}
              </ol>
            </Section>
          )}

          {(info.provide.length > 0 || info.get.length > 0) && (
            <Section title="Inputs → Outputs">
              {info.provide.length > 0 && (
                <div className="leading-snug">
                  <span className="font-medium">Provide:</span>
                  <ul className="list-disc space-y-0.5 pl-4">
                    {info.provide.map((s, i) => (
                      <li key={i}>{s}</li>
                    ))}
                  </ul>
                </div>
              )}
              {info.get.length > 0 && (
                <div className="mt-1 leading-snug">
                  <span className="font-medium">Get:</span>
                  <ul className="list-disc space-y-0.5 pl-4">
                    {info.get.map((s, i) => (
                      <li key={i}>{s}</li>
                    ))}
                  </ul>
                </div>
              )}
            </Section>
          )}

          {info.models.length > 0 && (
            <Section title="Models & endpoints">
              <div className="overflow-hidden rounded-md border border-border">
                <table className="w-full border-collapse text-[11px]">
                  <tbody>
                    {info.models.map((m, i) => (
                      <tr key={i} className="border-b border-border last:border-0 align-top">
                        <td className="whitespace-nowrap px-2 py-1 font-medium">
                          {m.name}
                          {m.kind && (
                            <span
                              className={cn(
                                'ml-1 rounded px-1 py-0.5 text-[9px] font-normal',
                                m.kind === 'endpoint'
                                  ? 'bg-primary/10 text-primary'
                                  : 'bg-muted text-muted-foreground',
                              )}
                            >
                              {m.kind}
                            </span>
                          )}
                        </td>
                        <td className="px-2 py-1 text-muted-foreground">{m.purpose}</td>
                        <td className="whitespace-nowrap px-2 py-1 font-mono text-[10px]">{m.io}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </Section>
          )}

          {info.runtime.length > 0 && (
            <Section title="Runtime & tips">
              <ul className="list-disc space-y-0.5 pl-4 leading-snug">
                {info.runtime.map((s, i) => (
                  <li key={i}>{s}</li>
                ))}
              </ul>
            </Section>
          )}
        </div>
      )}
    </span>
  )
}
