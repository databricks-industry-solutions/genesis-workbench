import { useMemo, useState } from 'react'
import { useMutation, useQuery } from '@tanstack/react-query'
import type { ColumnDef } from '@tanstack/react-table'

import { api } from '@/api/client'
import { DataTable } from '@/components/DataTable'
import { InfoPopover, type ScreenInfo } from '@/components/InfoPopover'
import { PlotlyChart as Plot } from '@/components/PlotlyChart'
import { RunSearchSection } from '@/components/RunSearchSection'
import type { CodonDesignSource, DBRunRow, OptimizedProtein } from '@/types/api'
import { cn } from '@/lib/utils'

// Reviewed against 01_run_codon_optimization.py (host alignment + CAI + λ added 2026-12-05):
// CodonFM runs in-process (batch, no endpoint); host codon-usage is a vendored constant.
const CODON_INFO: ScreenInfo = {
  whatItDoes:
    "Rewrites a protein's DNA coding sequence (synonymous codons only, so the protein is unchanged) to be more expressible — balancing CodonFM's context-aware codon preference with your target host's codon usage.",
  howItWorks: [
    'Back-translate the protein to a baseline (naive) CDS',
    'Score each codon’s synonyms with CodonFM in sequence context',
    'Blend with host codon usage by weight λ; pick the best synonym (2 passes)',
    'Verify the protein is identical',
    'Report masked PLL (model naturalness) + CAI (host adaptation), naive → optimized',
  ],
  provide: [
    'A protein: a table of {id, protein_sequence}, OR pick a prior Antibody / Enzyme design run, OR blank for a demo VHH',
    'Target host + host weight λ (0 = pure CodonFM, 1 = pure host / max-CAI)',
  ],
  get: [
    'Optimized CDS per protein (copy / FASTA / codon viewer with swapped codons highlighted)',
    'PLL gain + CAI (naive → optimized), GC%, codons changed, protein-identity check',
  ],
  models: [
    { name: 'CodonFM (Encodon-5B)', kind: 'in-process', purpose: 'context-aware per-codon plausibility (masked LM)', io: 'codon sequence → per-codon log-probs + masked PLL' },
    { name: 'Host codon usage', kind: 'in-process', purpose: 'host adaptation (CAI); vendored Kazusa fractions', io: 'host → relative adaptiveness w / CAI' },
  ],
  runtime: [
    'Batch — runs as a Databricks Job on an H100 (no serving endpoint)',
    'Pick a prior design run to carry a designed protein straight in; track in Search Past Runs below',
  ],
}

// Dumbbell colors (validated CVD-safe, light+dark): amber = naive (before),
// blue = optimized (after). Higher PLL = more expressible → optimized sits to
// the right. Neutral connector line.
const COLOR_NAIVE = '#d97706'
const COLOR_OPT = '#3b82f6'
const COLOR_LINK = '#9ca3af'

// Designed-protein ids from the reward-weighted design loops carry their
// iteration (e.g. "iter3_cand1"). sortByBestIteration groups candidates by
// iteration, orders the iterations by their top PLL gain (best-scoring
// iteration first), and sorts candidates by gain within each iteration. Ids
// without an iteration (demo / user-supplied) each form their own group, so
// this degrades to a plain gain sort.
function iterationOf(id: string): number | null {
  const m = /iter(\d+)/i.exec(id)
  return m ? Number(m[1]) : null
}

function gainValue(r: OptimizedProtein): number {
  return r.pll_gain == null ? Number.NEGATIVE_INFINITY : r.pll_gain
}

function sortByBestIteration(list: OptimizedProtein[]): OptimizedProtein[] {
  const groups = new Map<string, OptimizedProtein[]>()
  list.forEach((r) => {
    const it = iterationOf(r.id)
    const key = it == null ? `solo:${r.id}` : `iter:${it}`
    const g = groups.get(key)
    if (g) g.push(r)
    else groups.set(key, [r])
  })
  for (const g of groups.values()) g.sort((a, b) => gainValue(b) - gainValue(a))
  return [...groups.values()].sort((a, b) => gainValue(b[0]) - gainValue(a[0])).flat()
}

// Standard genetic code (DNA) for the codon viewer's amino-acid labels.
const DNA_CODON_TO_AA: Record<string, string> = {
  TTT: 'F', TTC: 'F', TTA: 'L', TTG: 'L', CTT: 'L', CTC: 'L', CTA: 'L', CTG: 'L',
  ATT: 'I', ATC: 'I', ATA: 'I', ATG: 'M', GTT: 'V', GTC: 'V', GTA: 'V', GTG: 'V',
  TCT: 'S', TCC: 'S', TCA: 'S', TCG: 'S', CCT: 'P', CCC: 'P', CCA: 'P', CCG: 'P',
  ACT: 'T', ACC: 'T', ACA: 'T', ACG: 'T', GCT: 'A', GCC: 'A', GCA: 'A', GCG: 'A',
  TAT: 'Y', TAC: 'Y', TAA: '*', TAG: '*', CAT: 'H', CAC: 'H', CAA: 'Q', CAG: 'Q',
  AAT: 'N', AAC: 'N', AAA: 'K', AAG: 'K', GAT: 'D', GAC: 'D', GAA: 'E', GAG: 'E',
  TGT: 'C', TGC: 'C', TGA: '*', TGG: 'W', CGT: 'R', CGC: 'R', CGA: 'R', CGG: 'R',
  AGT: 'S', AGC: 'S', AGA: 'R', AGG: 'R', GGT: 'G', GGC: 'G', GGA: 'G', GGG: 'G',
}

function aaOf(codon: string): string {
  return DNA_CODON_TO_AA[codon.toUpperCase()] ?? 'X'
}

function splitCodons(cds: string): string[] {
  const out: string[] = []
  for (let i = 0; i + 3 <= cds.length; i += 3) out.push(cds.slice(i, i + 3))
  return out
}

// Codon-level view of the optimized CDS, with codons swapped vs. the naive
// back-translation highlighted in amber (the synonymous changes the optimizer
// made; the protein is unchanged).
function CodonViewer({ protein, onClose }: { protein: OptimizedProtein; onClose: () => void }) {
  const opt = (protein.optimized_cds ?? '').toUpperCase()
  const naive = (protein.naive_cds ?? '').toUpperCase()
  const optCodons = splitCodons(opt)
  const naiveCodons = naive ? splitCodons(naive) : []
  const hasDiff = naiveCodons.length === optCodons.length && naiveCodons.length > 0
  const changed = hasDiff ? optCodons.filter((c, i) => c !== naiveCodons[i]).length : null

  return (
    <div className="rounded-md border border-border bg-card p-3">
      <div className="mb-2 flex items-center justify-between">
        <div className="text-[11px]">
          <span className="font-medium uppercase tracking-wide text-muted-foreground">
            Designed CDS
          </span>{' '}
          · <code className="font-mono">{protein.id}</code> · {optCodons.length} codons
          {changed != null && (
            <>
              {' '}·{' '}
              <span className="font-medium text-[#b45309] dark:text-[#f59e0b]">
                {changed} swapped vs naive
              </span>{' '}
              · protein identical
            </>
          )}
        </div>
        <button
          type="button"
          onClick={onClose}
          className="rounded border border-border px-1.5 py-0.5 text-[10px] hover:bg-muted"
        >
          Close
        </button>
      </div>

      {!hasDiff && (
        <div className="mb-2 text-[10px] text-muted-foreground">
          Swapped-codon highlighting appears for runs from the updated job; showing the optimized CDS.
        </div>
      )}

      <div className="flex flex-wrap gap-1">
        {optCodons.map((c, i) => {
          const isChanged = hasDiff && c !== naiveCodons[i]
          return (
            <div
              key={i}
              title={
                isChanged
                  ? `codon ${i + 1}: ${naiveCodons[i]} → ${c} (${aaOf(c)}, synonymous)`
                  : `codon ${i + 1}: ${c} (${aaOf(c)})`
              }
              className={cn(
                'flex flex-col items-center rounded px-1 py-0.5 leading-tight',
                isChanged
                  ? 'bg-[#d97706]/20 ring-1 ring-[#d97706]/50'
                  : 'bg-muted/40',
              )}
            >
              <span
                className={cn(
                  'text-[10px] font-semibold',
                  isChanged ? 'text-[#b45309] dark:text-[#f59e0b]' : 'text-muted-foreground',
                )}
              >
                {aaOf(c)}
              </span>
              <span
                className={cn(
                  'font-mono text-[10px]',
                  isChanged ? 'text-[#b45309] dark:text-[#f59e0b]' : '',
                )}
              >
                {c}
              </span>
            </div>
          )
        })}
      </div>

      <div className="mt-2 flex items-center gap-3 text-[10px] text-muted-foreground">
        <span className="inline-flex items-center gap-1">
          <span className="inline-block h-2 w-2 rounded-sm bg-[#d97706]/40 ring-1 ring-[#d97706]/50" />
          swapped vs naive (synonymous)
        </span>
        <button
          type="button"
          onClick={() => copy(opt)}
          className="rounded border border-border px-1.5 py-0.5 hover:bg-muted"
        >
          Copy CDS
        </button>
      </div>
    </div>
  )
}

function ts(): string {
  const d = new Date()
  return `${d.getFullYear()}${String(d.getMonth() + 1).padStart(2, '0')}${String(d.getDate()).padStart(2, '0')}_${String(d.getHours()).padStart(2, '0')}${String(d.getMinutes()).padStart(2, '0')}`
}

const HOSTS: { value: string; label: string }[] = [
  { value: 'mammalian', label: 'Mammalian (human)' },
  { value: 'e_coli', label: 'E. coli (K-12)' },
  { value: 'yeast', label: 'Yeast (S. cerevisiae)' },
]

export function CodonOptimizationTab() {
  const [inputTable, setInputTable] = useState('')
  const [outputTable, setOutputTable] = useState('')
  const [host, setHost] = useState('mammalian')
  const [hostWeight, setHostWeight] = useState(0.5)
  const [experiment, setExperiment] = useState('gwb_codon_optimization')
  const [runName, setRunName] = useState(`codon_optimization_${ts()}`)

  // "Pick a prior design run" (Workbench output→input): pull the designed
  // protein sequences from a completed Antibody Design / Enzyme Optimization run
  // into a {id, protein_sequence} table, then optimize them.
  const [pickerSource, setPickerSource] = useState<CodonDesignSource>('antibody')
  const [selectedRun, setSelectedRun] = useState('')
  const designRuns = useQuery({
    queryKey: ['large_molecule', 'codon_design_runs', pickerSource],
    queryFn: () => api.codonOptimizationDesignRuns(pickerSource),
    staleTime: 60_000,
  })
  const runs = designRuns.data?.runs ?? []
  const materialize = useMutation({
    mutationFn: ({ source, runId }: { source: CodonDesignSource; runId: string }) =>
      api.codonOptimizationMaterialize(source, runId),
    onSuccess: (res) => setInputTable(res.table),
  })
  const pickRun = (runId: string) => {
    setSelectedRun(runId)
    if (runId) materialize.mutate({ source: pickerSource, runId })
  }
  const switchSource = (s: CodonDesignSource) => {
    setPickerSource(s)
    setSelectedRun('')
    materialize.reset()
  }

  const [searchToken, setSearchToken] = useState(0)
  const start = useMutation({
    mutationFn: api.codonOptimizationStart,
    onSuccess: () => setSearchToken((t) => t + 1),
  })

  const canStart = !start.isPending && runName.trim()

  const runStart = () =>
    start.mutate({
      input_table: inputTable.trim(),
      output_table: outputTable.trim(),
      host,
      host_weight: hostWeight,
      mlflow_experiment: experiment,
      mlflow_run_name: runName,
    })

  return (
    <div className="space-y-4">
      <div className="flex items-center gap-1.5">
        <h3 className="text-sm font-semibold">Codon-Optimize Protein Coding Sequences with CodonFM</h3>
        <InfoPopover title="Codon Optimization" info={CODON_INFO} />
      </div>

      <div className="rounded-md border border-border bg-card p-3 text-xs">
        <div className="mb-2 font-medium uppercase tracking-wide text-muted-foreground">
          Optimize a designed protein from a prior run
        </div>
        <div className="mb-2 flex gap-1">
          {(
            [
              ['antibody', 'Antibody Design'],
              ['enzyme', 'Guided Enzyme Optimization'],
            ] as [CodonDesignSource, string][]
          ).map(([s, label]) => (
            <button
              key={s}
              type="button"
              onClick={() => switchSource(s)}
              className={cn(
                'rounded-full border px-3 py-1',
                s === pickerSource
                  ? 'border-primary bg-primary/10 text-primary'
                  : 'border-border text-muted-foreground hover:bg-accent',
              )}
            >
              {label}
            </button>
          ))}
        </div>
        <select
          value={selectedRun}
          onChange={(e) => pickRun(e.target.value)}
          disabled={materialize.isPending}
          className="w-full max-w-xl rounded-md border border-border bg-background px-3 py-2 text-sm disabled:opacity-50"
        >
          <option value="">
            {designRuns.isLoading
              ? 'Loading runs…'
              : runs.length
                ? '— pick a run —'
                : 'No completed runs for this source'}
          </option>
          {runs.map((r) => (
            <option key={r.run_id} value={r.run_id}>
              {r.run_name} · {r.experiment_name}
            </option>
          ))}
        </select>
        {materialize.isPending && (
          <span className="mt-1 block text-[10px] text-muted-foreground">
            Reading designed sequences…
          </span>
        )}
        {materialize.data && (
          <span className="mt-1 block text-[10px] text-success">
            ✓ Loaded {materialize.data.n} designed sequence
            {materialize.data.n === 1 ? '' : 's'} → <code>{materialize.data.table}</code>
          </span>
        )}
        {materialize.error && (
          <span className="mt-1 block text-[10px] text-destructive">
            {String(materialize.error)}
          </span>
        )}
        <span className="mt-1 block text-[10px] text-muted-foreground">
          Materializes the run&apos;s best designed proteins into a table and fills the input below.
          Edit or clear it to optimize something else.
        </span>
      </div>

      <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
        <label className="block text-xs">
          <span className="mb-1 block uppercase tracking-wide text-muted-foreground">
            Input proteins table (optional)
          </span>
          <input
            value={inputTable}
            onChange={(e) => setInputTable(e.target.value)}
            placeholder="catalog.schema.table with columns: id, protein_sequence"
            className="w-full rounded-md border border-border bg-background px-3 py-2 font-mono text-xs"
          />
          <span className="mt-1 block text-[10px] text-muted-foreground">
            Blank → optimize the built-in demo VHH protein.
          </span>
        </label>
        <label className="block text-xs">
          <span className="mb-1 block uppercase tracking-wide text-muted-foreground">
            Output table (optional)
          </span>
          <input
            value={outputTable}
            onChange={(e) => setOutputTable(e.target.value)}
            placeholder="catalog.schema.codon_optimization_results (default)"
            className="w-full rounded-md border border-border bg-background px-3 py-2 font-mono text-xs"
          />
        </label>
      </div>

      <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
        <label className="block text-xs">
          <span className="mb-1 block uppercase tracking-wide text-muted-foreground">
            Target expression host
          </span>
          <select
            value={host}
            onChange={(e) => setHost(e.target.value)}
            className="w-full rounded-md border border-border bg-background px-3 py-2 text-sm"
          >
            {HOSTS.map((h) => (
              <option key={h.value} value={h.value}>
                {h.label}
              </option>
            ))}
          </select>
          <span className="mt-1 block text-[10px] text-muted-foreground">
            Host codon-usage steers synonymous-codon choice (Kazusa-derived, vendored).
          </span>
        </label>

        <label className="block text-xs">
          <span className="mb-1 flex items-center justify-between uppercase tracking-wide text-muted-foreground">
            <span>Host weight λ</span>
            <span className="font-mono text-foreground">{hostWeight.toFixed(2)}</span>
          </span>
          <input
            type="range"
            min={0}
            max={1}
            step={0.05}
            value={hostWeight}
            onChange={(e) => setHostWeight(Number(e.target.value))}
            className="w-full accent-primary"
          />
          <span className="mt-1 block text-[10px] text-muted-foreground">
            0 = pure CodonFM (context-plausible codons) · 1 = pure host codon usage (max CAI). The
            blend keeps the protein identical and reports both PLL gain and CAI.
          </span>
        </label>
      </div>

      <div className="rounded-md border border-border bg-card p-3 text-xs">
        <div className="mb-2 font-medium uppercase tracking-wide text-muted-foreground">
          MLflow tracking
        </div>
        <div className="grid grid-cols-1 gap-2 md:grid-cols-2">
          <label className="block">
            <span className="mb-1 block text-muted-foreground">Experiment</span>
            <input
              value={experiment}
              onChange={(e) => setExperiment(e.target.value)}
              className="w-full rounded-md border border-border bg-background px-3 py-2 text-sm"
            />
          </label>
          <label className="block">
            <span className="mb-1 block text-muted-foreground">Run name</span>
            <input
              value={runName}
              onChange={(e) => setRunName(e.target.value)}
              className="w-full rounded-md border border-border bg-background px-3 py-2 text-sm"
            />
          </label>
        </div>
      </div>

      <div>
        <button
          onClick={runStart}
          disabled={!canStart}
          className="rounded-md bg-primary px-4 py-2 text-sm font-medium text-primary-foreground hover:opacity-90 disabled:opacity-50"
        >
          {start.isPending ? 'Dispatching…' : 'Run optimization'}
        </button>
      </div>

      {start.data && (
        <div className="rounded-md border border-success/40 bg-success/10 p-3 text-xs">
          <span className="text-success">✓ Job dispatched.</span> Run ID{' '}
          <code className="rounded bg-muted px-1">{start.data.job_run_id}</code>{' '}
          {start.data.run_url && (
            <a
              href={start.data.run_url}
              target="_blank"
              rel="noreferrer"
              className="text-primary hover:underline"
            >
              View in Databricks ↗
            </a>
          )}
        </div>
      )}
      {start.error && (
        <div className="rounded-md border border-destructive/40 bg-destructive/10 p-3 text-xs text-destructive">
          {String(start.error)}
        </div>
      )}

      <RunSearchSection
        searchKey={['large_molecule', 'codon_optimization', 'search'] as const}
        searchFn={api.codonOptimizationSearch}
        detailLabel="Input proteins table"
        initialText="codon_optimization"
        viewableStatuses={['complete']}
        searchToken={searchToken}
        renderDialog={(run) => <OptimizedResultsBody run={run} />}
      />
    </div>
  )
}

function fmt(v: number | null, digits = 3): string {
  return v == null ? '—' : v.toFixed(digits)
}

function copy(text: string) {
  void navigator.clipboard?.writeText(text)
}

function downloadFasta(id: string, cds: string) {
  const blob = new Blob([`>${id}_optimized\n${cds}\n`], { type: 'text/plain' })
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = `${id}_optimized_cds.fasta`
  a.click()
  URL.revokeObjectURL(url)
}

function OptimizedResultsBody({ run }: { run: DBRunRow }) {
  const results = useQuery({
    queryKey: ['db', 'codon_optimization_results', run.run_id],
    queryFn: () => api.codonOptimizationResults(run.run_id),
    staleTime: 60_000,
  })
  const [seqId, setSeqId] = useState<string | null>(null)

  const cols = useMemo<ColumnDef<OptimizedProtein, unknown>[]>(
    () => [
      { id: 'id', header: 'Protein', accessorKey: 'id' },
      { id: 'host', header: 'Host', cell: (c) => c.row.original.host ?? '—' },
      {
        id: 'preserved',
        header: 'Protein',
        cell: (c) => {
          const p = c.row.original.protein_preserved
          if (p == null) return '—'
          return String(p).toLowerCase() === 'true' ? '✓ preserved' : '✗ changed'
        },
      },
      {
        id: 'codons',
        header: 'Codons changed',
        cell: (c) => {
          const r = c.row.original
          return r.n_codons == null ? '—' : `${fmt(r.n_changed, 0)} / ${fmt(r.n_codons, 0)}`
        },
      },
      {
        id: 'gc',
        header: 'GC %',
        cell: (c) => {
          const r = c.row.original
          return r.gc_naive == null && r.gc_optimized == null
            ? '—'
            : `${fmt(r.gc_naive, 1)} → ${fmt(r.gc_optimized, 1)}`
        },
      },
      {
        id: 'cai',
        header: 'CAI (host)',
        cell: (c) => {
          const r = c.row.original
          if (r.cai_naive == null && r.cai_optimized == null) return '—'
          return (
            <span className="whitespace-nowrap tabular-nums">
              <span className="font-mono">
                {fmt(r.cai_naive, 2)} → {fmt(r.cai_optimized, 2)}
              </span>
              {r.cai_gain != null && (
                <span className="ml-1.5 font-semibold text-[#1d4ed8] dark:text-[#60a5fa]">
                  {r.cai_gain >= 0 ? `+${r.cai_gain.toFixed(2)}` : r.cai_gain.toFixed(2)}
                </span>
              )}
            </span>
          )
        },
      },
      {
        id: 'pll',
        header: 'PLL naive → optimized',
        accessorFn: (r) => r.pll_gain,
        cell: (c) => {
          const r = c.row.original
          if (r.pll_naive == null && r.pll_optimized == null) return '—'
          const g = r.pll_gain
          return (
            <span className="whitespace-nowrap tabular-nums">
              <span className="font-mono">
                {fmt(r.pll_naive, 1)} → {fmt(r.pll_optimized, 1)}
              </span>
              {g != null && (
                <span className="ml-1.5 font-semibold text-[#1d4ed8] dark:text-[#60a5fa]">
                  {g >= 0 ? `+${g.toFixed(2)}` : g.toFixed(2)}
                </span>
              )}
            </span>
          )
        },
      },
      {
        id: 'cds',
        header: 'Optimized CDS',
        cell: (c) => {
          const r = c.row.original
          if (!r.optimized_cds) return '—'
          return (
            <div className="flex items-center gap-2">
              <span className="text-[10px] text-muted-foreground">{r.optimized_cds.length} nt</span>
              <button
                onClick={() => setSeqId((cur) => (cur === r.id ? null : r.id))}
                className="rounded border border-border px-1.5 py-0.5 text-[10px] hover:bg-muted"
              >
                View
              </button>
              <button
                onClick={() => copy(r.optimized_cds as string)}
                className="rounded border border-border px-1.5 py-0.5 text-[10px] hover:bg-muted"
              >
                Copy
              </button>
              <button
                onClick={() => downloadFasta(r.id, r.optimized_cds as string)}
                className="rounded border border-border px-1.5 py-0.5 text-[10px] hover:bg-muted"
              >
                FASTA ⬇
              </button>
            </div>
          )
        },
      },
    ],
    [],
  )

  if (results.isLoading) return <div className="text-sm text-muted-foreground">Loading…</div>
  if (results.error)
    return (
      <div className="rounded-md border border-destructive/40 bg-destructive/10 p-3 text-sm text-destructive">
        {String(results.error)}
      </div>
    )
  if (!results.data) return null

  if (results.data.total === 0) {
    return (
      <div className="rounded-md border border-border bg-muted/30 p-4 text-sm text-muted-foreground">
        No optimized proteins were logged for this run.
      </div>
    )
  }

  const rows = results.data.proteins
  const ok = rows.filter((r) => !r.error)
  const failed = rows.filter((r) => r.error)
  // Best-scoring iteration first: group by design iteration, order iterations by
  // their top PLL gain, candidates by gain within an iteration.
  const orderedOk = sortByBestIteration(ok)
  const orderedRows = sortByBestIteration(rows)
  const best = orderedOk[0]

  // Dumbbell: PLL naive → optimized per protein (best-iteration order, top 25),
  // reversed so the top of the plot is the best candidate of the best iteration.
  const plotRows = orderedOk
    .filter((r) => r.pll_naive != null && r.pll_optimized != null)
    .slice(0, 25)
  const chartRows = [...plotRows].reverse()
  const ids = chartRows.map((r) => r.id)
  const naiveX = chartRows.map((r) => r.pll_naive as number)
  const optX = chartRows.map((r) => r.pll_optimized as number)
  const linkX: (number | null)[] = []
  const linkY: (string | null)[] = []
  chartRows.forEach((r) => {
    linkX.push(r.pll_naive as number, r.pll_optimized as number, null)
    linkY.push(r.id, r.id, null)
  })
  const gainTxt = chartRows.map((r) => (r.pll_gain == null ? '' : `+${r.pll_gain.toFixed(1)}`))
  const hover = chartRows.map(
    (r) =>
      `<b>${r.id}</b><br>naive PLL ${fmt(r.pll_naive, 2)}<br>optimized PLL ${fmt(r.pll_optimized, 2)}<br>` +
      `gain ${r.pll_gain == null ? '—' : (r.pll_gain >= 0 ? '+' : '') + r.pll_gain.toFixed(2)} · ` +
      `${fmt(r.n_changed, 0)}/${fmt(r.n_codons, 0)} codons · GC ${fmt(r.gc_naive, 1)}→${fmt(r.gc_optimized, 1)}%<extra></extra>`,
  )
  const allPll = [...naiveX, ...optX]
  const pMin = allPll.length ? Math.min(...allPll) : 0
  const pMax = allPll.length ? Math.max(...allPll) : 1
  const span = pMax - pMin || 1
  const pad = Math.max(span * 0.08, 0.4)
  const chartHeight = Math.max(150, chartRows.length * 36 + 70)

  return (
    <div className="space-y-3 text-xs">
      <div className="text-sm">
        <strong>{ok.length.toLocaleString()}</strong> optimized protein{ok.length === 1 ? '' : 's'}{' '}
        (ranked by PLL gain)
      </div>

      {best && (
        <div className="grid grid-cols-2 gap-2 rounded-md border border-border bg-card p-3 md:grid-cols-5">
          <div>
            <div className="text-[10px] uppercase tracking-wide text-muted-foreground">PLL gain</div>
            <div className="text-base font-semibold text-success">
              {best.pll_gain == null
                ? '—'
                : best.pll_gain >= 0
                  ? `+${best.pll_gain.toFixed(3)}`
                  : best.pll_gain.toFixed(3)}
            </div>
          </div>
          <div>
            <div className="text-[10px] uppercase tracking-wide text-muted-foreground">
              CAI (host)
            </div>
            <div className="text-base font-semibold text-[#1d4ed8] dark:text-[#60a5fa]">
              {best.cai_optimized == null ? '—' : best.cai_optimized.toFixed(2)}
              {best.cai_gain != null && (
                <span className="ml-1 text-[11px] font-normal text-muted-foreground">
                  ({best.cai_gain >= 0 ? '+' : ''}
                  {best.cai_gain.toFixed(2)})
                </span>
              )}
            </div>
          </div>
          <div>
            <div className="text-[10px] uppercase tracking-wide text-muted-foreground">
              Codons changed
            </div>
            <div className="text-base font-semibold">
              {best.n_codons == null ? '—' : `${fmt(best.n_changed, 0)} / ${fmt(best.n_codons, 0)}`}
            </div>
          </div>
          <div>
            <div className="text-[10px] uppercase tracking-wide text-muted-foreground">
              Protein identity
            </div>
            <div className="text-base font-semibold">
              {best.protein_preserved == null
                ? '—'
                : String(best.protein_preserved).toLowerCase() === 'true'
                  ? '✓ preserved'
                  : '✗ changed'}
            </div>
          </div>
          <div>
            <div className="text-[10px] uppercase tracking-wide text-muted-foreground">GC %</div>
            <div className="text-base font-semibold">
              {fmt(best.gc_naive, 1)} → {fmt(best.gc_optimized, 1)}
            </div>
          </div>
        </div>
      )}

      {chartRows.length > 0 && (
        <div className="rounded-md border border-border bg-card p-3">
          <div className="mb-1 text-[11px] font-medium uppercase tracking-wide text-muted-foreground">
            Masked PLL: naive → optimized{plotRows.length > 1 ? ' · best iteration first' : ''}
          </div>
          <Plot
            data={[
              {
                type: 'scatter',
                mode: 'lines',
                x: linkX,
                y: linkY,
                line: { color: COLOR_LINK, width: 2 },
                hoverinfo: 'skip',
                showlegend: false,
              },
              {
                type: 'scatter',
                mode: 'markers',
                x: naiveX,
                y: ids,
                name: 'Naive',
                marker: { color: COLOR_NAIVE, size: 11 },
                hovertext: hover,
                hoverinfo: 'text',
              },
              {
                type: 'scatter',
                mode: 'markers+text',
                x: optX,
                y: ids,
                name: 'Optimized',
                marker: { color: COLOR_OPT, size: 11 },
                text: gainTxt,
                textposition: 'middle right',
                textfont: { size: 10 },
                hovertext: hover,
                hoverinfo: 'text',
              },
            ]}
            layout={{
              height: chartHeight,
              margin: { l: 12, r: 64, t: 6, b: 40 },
              font: { size: 11 },
              xaxis: {
                title: { text: 'Masked PLL  (higher = more expressible →)' },
                range: [pMin - pad, pMax + span * 0.22 + pad],
                zeroline: false,
              },
              yaxis: { type: 'category', automargin: true, ticksuffix: '  ' },
              showlegend: true,
              legend: { orientation: 'h', y: 1.12, x: 0 },
            }}
            config={{ displayModeBar: false, responsive: true }}
            style={{ width: '100%', height: chartHeight }}
            useResizeHandler
          />
        </div>
      )}

      <DataTable columns={cols} data={orderedRows} />

      {(() => {
        const sel = seqId ? rows.find((r) => r.id === seqId && r.optimized_cds) : undefined
        return sel ? <CodonViewer protein={sel} onClose={() => setSeqId(null)} /> : null
      })()}

      {failed.length > 0 && (
        <div className="rounded-md border border-destructive/40 bg-destructive/10 p-3 text-[11px] text-destructive">
          {failed.length} protein{failed.length === 1 ? '' : 's'} could not be optimized:
          <ul className="mt-1 list-disc pl-4">
            {failed.map((f) => (
              <li key={f.id}>
                <code>{f.id}</code>: {f.error}
              </li>
            ))}
          </ul>
        </div>
      )}

      <p className="text-[11px] text-muted-foreground">
        Higher PLL gain = the optimized CDS is a more likely / better-expressed coding sequence under
        CodonFM, with the protein held identical. GC% is reported for manufacturability context.
      </p>
    </div>
  )
}
