// Reusable "Read from Volume" control.
//
// A small icon button that opens a dialog, reads a UTF-8 text file from a UC
// Volume path (via POST /api/volume/read_text), previews it, and hands the
// content back through `onLoad`. Domain-agnostic — drop it next to any heading
// where a user might otherwise paste a file (antigen/motif PDB, FASTA, …).
import { useState } from 'react'
import { useMutation } from '@tanstack/react-query'

import { api } from '@/api/client'
import { Dialog } from '@/components/Dialog'
import { MaterialIcon } from '@/components/MaterialIcon'

export function ReadFromVolume({
  onLoad,
  title = 'Read from Volume',
  placeholder = '/Volumes/<catalog>/<schema>/<volume>/file.pdb',
  accept,
}: {
  onLoad: (content: string, filename: string) => void
  title?: string
  placeholder?: string
  accept?: string // advisory hint shown to the user, e.g. ".pdb, .cif"
}) {
  const [open, setOpen] = useState(false)
  const [path, setPath] = useState('')
  const [preview, setPreview] = useState<{ filename: string; size: number; content: string } | null>(null)

  const read = useMutation({
    mutationFn: () => api.readVolumeFile(path.trim()),
    onSuccess: (res) => setPreview({ filename: res.filename, size: res.size_bytes, content: res.content }),
  })

  const valid = path.trim().startsWith('/Volumes/')

  function close() {
    setOpen(false)
    setPreview(null)
    read.reset()
  }

  return (
    <>
      <button
        type="button"
        title={title}
        onClick={() => setOpen(true)}
        className="inline-flex items-center rounded-md border border-border p-1 text-muted-foreground hover:bg-accent hover:text-foreground"
      >
        <MaterialIcon name="folder_open" className="text-base" />
      </button>

      <Dialog open={open} onClose={close} title={title} width="max-w-2xl">
        <div className="space-y-3 text-xs">
          <div className="flex gap-2">
            <input
              value={path}
              onChange={(e) => setPath(e.target.value)}
              placeholder={placeholder}
              className="min-w-0 flex-1 rounded-md border border-border bg-background px-2 py-1 font-mono"
              onKeyDown={(e) => e.key === 'Enter' && valid && read.mutate()}
            />
            <button
              type="button"
              onClick={() => read.mutate()}
              disabled={!valid || read.isPending}
              className="rounded-md border border-border px-3 py-1 hover:bg-accent disabled:opacity-40"
            >
              {read.isPending ? 'Reading…' : 'Read'}
            </button>
          </div>

          {accept && <p className="text-muted-foreground">Expected: {accept}</p>}
          {!valid && path.trim().length > 0 && (
            <p className="text-destructive">Path must start with /Volumes/.</p>
          )}
          {read.isError && <p className="text-destructive">{String(read.error)}</p>}

          {preview && (
            <div className="space-y-2">
              <p className="text-muted-foreground">
                {preview.filename} — {(preview.size / 1024).toFixed(1)} KB
              </p>
              <pre className="max-h-48 overflow-auto rounded-md border border-border bg-muted/30 p-2 text-[10px] leading-tight">
                {preview.content.slice(0, 4000)}
                {preview.content.length > 4000 ? '\n… (preview truncated)' : ''}
              </pre>
              <div className="flex justify-end">
                <button
                  type="button"
                  onClick={() => {
                    onLoad(preview.content, preview.filename)
                    close()
                  }}
                  className="rounded-md border border-primary/50 bg-primary/10 px-3 py-1 text-primary hover:bg-primary/20"
                >
                  Use this file
                </button>
              </div>
            </div>
          )}
        </div>
      </Dialog>
    </>
  )
}
