import { useMemo, useState } from 'react'
import { useMutation, useQuery } from '@tanstack/react-query'
import type { ColumnDef } from '@tanstack/react-table'

import { api } from '@/api/client'
import { DataTable } from '@/components/DataTable'
import { InfoPopover, type ScreenInfo } from '@/components/InfoPopover'
import { PlotlyChart as Plot } from '@/components/PlotlyChart'
import { RunSearchSection } from '@/components/RunSearchSection'
import type { DBRunRow, ScoredVariant } from '@/types/api'
import { cn } from '@/lib/utils'

type PickerSource = 'ingestion' | 'annotation'

// Reviewed against 01_run_variant_scoring.py (Glow-schema input + coding prefilter + cap,
// and the pick-a-prior-run picker, added 2026-12-04). CodonFM-CDWT runs in-process (batch).
const VARIANT_SCORING_INFO: ScreenInfo = {
  whatItDoes:
    "Scores coding variants by how disruptive CodonFM finds the alternate codon — surfacing novel / VUS / synonymous variants that ClinVar annotation can't call.",
  howItWorks: [
    'Resolve each variant to its transcript codon (GENCODE + GRCh38)',
    'Mask the codon; CodonFM-CDWT scores ref vs alt → log-likelihood ratio (LLR)',
    'Higher LLR = alt codon less plausible = more likely disruptive',
    'Rank variants; large tables are pre-filtered to coding exons and capped',
  ],
  provide: [
    'A variants table — native chrom/pos/ref/alt OR a VCF/Glow-ingested table',
    'OR pick a prior VCF Ingestion / Variant Annotation run; OR blank for a demo set',
  ],
  get: [
    'Variants ranked by CodonFM LLR (gene, transcript, codon + AA change, synonymous flag)',
    'A ranked-LLR chart + table, with input / coding / scored counts',
  ],
  models: [
    { name: 'CodonFM-CDWT (Encodon-5B)', kind: 'in-process', purpose: 'masked ref/alt codon likelihood for variant effect', io: 'ref/alt codon + context → ref LL, alt LL, LLR' },
    { name: 'GENCODE + GRCh38', purpose: 'resolve variant → transcript CDS codon', io: 'chrom/pos/ref/alt → transcript, codon, ref/alt codon' },
  ],
  runtime: [
    'Batch — runs as a Databricks Job on an H100 (no serving endpoint)',
    'Whole-exome tables: restricted to GENCODE chroms + coding exons, capped at max_variants (default 5000)',
    'Track progress in Search Past Runs below',
  ],
}

// Standard genetic code (DNA codons) — lets the result view classify each scored
// variant as synonymous (same amino acid) vs. missense, the distinction that
// makes CodonFM complementary to ClinVar annotation.
const CODON_TABLE: Record<string, string> = {
  TTT: 'F', TTC: 'F', TTA: 'L', TTG: 'L', CTT: 'L', CTC: 'L', CTA: 'L', CTG: 'L',
  ATT: 'I', ATC: 'I', ATA: 'I', ATG: 'M', GTT: 'V', GTC: 'V', GTA: 'V', GTG: 'V',
  TCT: 'S', TCC: 'S', TCA: 'S', TCG: 'S', CCT: 'P', CCC: 'P', CCA: 'P', CCG: 'P',
  ACT: 'T', ACC: 'T', ACA: 'T', ACG: 'T', GCT: 'A', GCC: 'A', GCA: 'A', GCG: 'A',
  TAT: 'Y', TAC: 'Y', TAA: '*', TAG: '*', CAT: 'H', CAC: 'H', CAA: 'Q', CAG: 'Q',
  AAT: 'N', AAC: 'N', AAA: 'K', AAG: 'K', GAT: 'D', GAC: 'D', GAA: 'E', GAG: 'E',
  TGT: 'C', TGC: 'C', TGA: '*', TGG: 'W', CGT: 'R', CGC: 'R', CGA: 'R', CGG: 'R',
  AGT: 'S', AGC: 'S', AGA: 'R', AGG: 'R', GGT: 'G', GGC: 'G', GGA: 'G', GGG: 'G',
}

function translateCodon(c?: string | null): string | null {
  if (!c) return null
  const u = c.toUpperCase().replace(/U/g, 'T')
  return CODON_TABLE[u] ?? null
}

type EnrichedVariant = ScoredVariant & {
  aaRef: string | null
  aaAlt: string | null
  synonymous: boolean
  aaChange: string
}

function enrichVariant(v: ScoredVariant): EnrichedVariant {
  const aaRef = translateCodon(v.ref_codon)
  const aaAlt = translateCodon(v.alt_codon)
  const synonymous = !!aaRef && !!aaAlt && aaRef === aaAlt
  let aaChange = '—'
  if (aaRef && aaAlt) aaChange = synonymous ? `${aaRef} =` : `${aaRef} → ${aaAlt}`
  return { ...v, aaRef, aaAlt, synonymous, aaChange }
}

// Validated 2-hue categorical pair (dataviz validator, light+dark): amber marks
// the synonymous variants (the attention category — what ClinVar can't call),
// blue the missense / other. Length (bar) encodes LLR magnitude.
const COLOR_SYN = '#d97706'
const COLOR_OTHER = '#3b82f6'

function ts(): string {
  const d = new Date()
  return `${d.getFullYear()}${String(d.getMonth() + 1).padStart(2, '0')}${String(d.getDate()).padStart(2, '0')}_${String(d.getHours()).padStart(2, '0')}${String(d.getMinutes()).padStart(2, '0')}`
}

export function VariantScoringTab() {
  const [inputTable, setInputTable] = useState('')
  const [outputTable, setOutputTable] = useState('')
  const [experiment, setExperiment] = useState('gwb_variant_scoring')
  const [runName, setRunName] = useState(`variant_scoring_${ts()}`)

  // "Pick a prior run" (Workbench output→input composability): fill the input
  // table from a completed upstream genomics run — a VCF Ingestion run's
  // ingested variants table, or a Variant Annotation run's full input table.
  const ingPicker = useQuery({
    queryKey: ['genomics', 'vcf_ingestion', 'successful'],
    queryFn: api.vcfIngestionSuccessful,
    staleTime: 60_000,
  })
  const annPicker = useQuery({
    queryKey: ['genomics', 'variant_annotation', 'successful'],
    queryFn: api.variantAnnotationSuccessful,
    staleTime: 60_000,
  })
  const ingRuns = ingPicker.data?.runs ?? []
  const annRuns = annPicker.data?.runs ?? []
  const hasPickable = ingRuns.length > 0 || annRuns.length > 0

  const [pickerSource, setPickerSource] = useState<PickerSource>('ingestion')
  const [selectedRun, setSelectedRun] = useState('')

  const pickRun = (runId: string) => {
    setSelectedRun(runId)
    if (!runId) return
    if (pickerSource === 'ingestion') {
      const row = ingRuns.find((r) => r.run_id === runId)
      if (row?.output_table) setInputTable(row.output_table)
    } else {
      const row = annRuns.find((r) => r.run_id === runId)
      if (row?.variants_table) setInputTable(row.variants_table)
    }
  }

  const [searchToken, setSearchToken] = useState(0)
  const start = useMutation({
    mutationFn: api.variantScoringStart,
    onSuccess: () => setSearchToken((t) => t + 1),
  })

  const canStart = !start.isPending && runName.trim()

  const runStart = () =>
    start.mutate({
      input_table: inputTable.trim(),
      output_table: outputTable.trim(),
      mlflow_experiment: experiment,
      mlflow_run_name: runName,
    })

  return (
    <div className="space-y-4">
      <div className="flex items-center gap-1.5">
        <h3 className="text-sm font-semibold">Score Coding Variants with CodonFM</h3>
        <InfoPopover title="Variant Scoring" info={VARIANT_SCORING_INFO} />
      </div>

      {hasPickable && (
        <div className="rounded-md border border-border bg-card p-3 text-xs">
          <div className="mb-2 font-medium uppercase tracking-wide text-muted-foreground">
            Score the output of a prior run
          </div>
          <div className="mb-2 flex gap-1">
            {(
              [
                ['ingestion', 'VCF Ingestion'],
                ['annotation', 'Variant Annotation'],
              ] as [PickerSource, string][]
            ).map(([s, label]) => (
              <button
                key={s}
                type="button"
                onClick={() => {
                  setPickerSource(s)
                  setSelectedRun('')
                }}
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
            className="w-full max-w-xl rounded-md border border-border bg-background px-3 py-2 text-sm"
          >
            <option value="">— pick a run —</option>
            {(pickerSource === 'ingestion' ? ingRuns : annRuns).map((r) => (
              <option key={r.run_id} value={r.run_id}>
                {r.run_name} · {r.experiment_name}
              </option>
            ))}
          </select>
          <span className="mt-1 block text-[10px] text-muted-foreground">
            Fills the input table below — ingestion → the ingested variants table; annotation → the
            full table it annotated. Edit or clear it to score a different table.
          </span>
        </div>
      )}

      <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
        <label className="block text-xs">
          <span className="mb-1 block uppercase tracking-wide text-muted-foreground">
            Input variants table (optional)
          </span>
          <input
            value={inputTable}
            onChange={(e) => setInputTable(e.target.value)}
            placeholder="catalog.schema.table of coding variants: chrom,pos,ref,alt[,id]"
            className="w-full rounded-md border border-border bg-background px-3 py-2 font-mono text-xs"
          />
          <span className="mt-1 block text-[10px] text-muted-foreground">
            Blank → score the built-in demo variants.
          </span>
        </label>
        <label className="block text-xs">
          <span className="mb-1 block uppercase tracking-wide text-muted-foreground">
            Output table (optional)
          </span>
          <input
            value={outputTable}
            onChange={(e) => setOutputTable(e.target.value)}
            placeholder="catalog.schema.variant_scoring_results (default)"
            className="w-full rounded-md border border-border bg-background px-3 py-2 font-mono text-xs"
          />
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
          {start.isPending ? 'Dispatching…' : 'Run scoring'}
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
        searchKey={['genomics', 'variant_scoring', 'search'] as const}
        searchFn={api.variantScoringSearch}
        detailLabel="Input table"
        initialText="variant_scoring"
        viewableStatuses={['complete']}
        searchToken={searchToken}
        renderDialog={(run) => <ScoredResultsBody run={run} />}
      />
    </div>
  )
}

function StatTile({
  label,
  value,
  sub,
  tone,
}: {
  label: string
  value: string
  sub?: string
  tone?: 'default' | 'accent' | 'amber'
}) {
  const valueCls =
    tone === 'accent'
      ? 'text-primary'
      : tone === 'amber'
        ? 'text-[#b45309] dark:text-[#f59e0b]'
        : ''
  return (
    <div>
      <div className="text-[10px] uppercase tracking-wide text-muted-foreground">{label}</div>
      <div className={cn('text-base font-semibold tabular-nums', valueCls)}>{value}</div>
      {sub && <div className="truncate text-[10px] text-muted-foreground">{sub}</div>}
    </div>
  )
}

function ScoredResultsBody({ run }: { run: DBRunRow }) {
  const results = useQuery({
    queryKey: ['db', 'variant_scoring_results', run.run_id],
    queryFn: () => api.variantScoringResults(run.run_id),
    staleTime: 60_000,
  })

  const variants = useMemo<EnrichedVariant[]>(
    () => (results.data?.variants ?? []).map(enrichVariant),
    [results.data],
  )

  const cols = useMemo<ColumnDef<EnrichedVariant, unknown>[]>(
    () => [
      { id: 'id', header: 'Variant', accessorKey: 'id' },
      { id: 'gene', header: 'Gene', cell: (c) => c.row.original.gene ?? '—' },
      {
        id: 'codon',
        header: 'Codon',
        cell: (c) => {
          const r = c.row.original
          return r.ref_codon && r.alt_codon ? (
            <span className="font-mono">
              {r.ref_codon} → {r.alt_codon}
            </span>
          ) : (
            '—'
          )
        },
      },
      {
        id: 'aa',
        header: 'AA change',
        cell: (c) => {
          const r = c.row.original
          return (
            <span className="inline-flex items-center gap-1.5">
              <span className="font-mono">{r.aaChange}</span>
              {r.synonymous && (
                <span className="rounded bg-[#d97706]/15 px-1 text-[10px] font-medium text-[#b45309] dark:text-[#f59e0b]">
                  synonymous
                </span>
              )}
            </span>
          )
        },
      },
      { id: 'strand', header: 'Strand', cell: (c) => c.row.original.strand ?? '—' },
      {
        id: 'codonfm_llr',
        header: 'CodonFM LLR',
        accessorFn: (r) => (r.codonfm_llr == null ? null : r.codonfm_llr),
        cell: (c) => {
          const v = c.row.original.codonfm_llr
          return v == null ? (
            '—'
          ) : (
            <span className="font-medium tabular-nums">{v.toFixed(3)}</span>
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
        No scored variants were logged for this run.
      </div>
    )
  }

  // Backend returns rows ranked by LLR desc (NULLS LAST).
  const scored = variants.filter((v) => v.codonfm_llr != null)
  const topVariant = scored[0]
  const synCount = variants.filter((v) => v.synonymous).length
  const geneCount = new Set(variants.map((v) => v.gene).filter(Boolean)).size

  // Chart: top 25 scored variants; reverse so the highest LLR sits at the top of
  // the horizontal bars. Two traces (synonymous / other) give the legend + color
  // identity; bar length is the LLR magnitude.
  const chartRows = [...scored.slice(0, 25)].reverse()
  const labels = chartRows.map((v) => v.id)
  const synX = chartRows.map((v) => (v.synonymous ? v.codonfm_llr : null))
  const othX = chartRows.map((v) => (!v.synonymous ? v.codonfm_llr : null))
  const hover = chartRows.map(
    (v) =>
      `<b>${v.id}</b>${v.gene ? ` · ${v.gene}` : ''}<br>` +
      `${v.ref_codon ?? '?'} → ${v.alt_codon ?? '?'} (${v.aaChange})<br>` +
      `LLR ${v.codonfm_llr != null ? v.codonfm_llr.toFixed(3) : '—'}` +
      `${v.synonymous ? ' · synonymous' : ''}<extra></extra>`,
  )
  const txt = (xs: (number | null)[]) => xs.map((v) => (v == null ? '' : v.toFixed(2)))
  const chartHeight = Math.max(170, chartRows.length * 28 + 60)

  return (
    <div className="space-y-3 text-xs">
      <div className="grid grid-cols-2 gap-2 rounded-md border border-border bg-card p-3 md:grid-cols-4">
        <StatTile label="Variants scored" value={results.data.total.toLocaleString()} />
        <StatTile
          label="Most disruptive"
          value={topVariant?.codonfm_llr != null ? topVariant.codonfm_llr.toFixed(2) : '—'}
          sub={topVariant?.id}
          tone="accent"
        />
        <StatTile
          label="Synonymous flagged"
          value={synCount.toLocaleString()}
          sub="annotation can't call"
          tone="amber"
        />
        <StatTile label="Genes" value={geneCount.toLocaleString()} />
      </div>

      {chartRows.length > 0 && (
        <div className="rounded-md border border-border bg-card p-3">
          <div className="mb-1 text-[11px] font-medium uppercase tracking-wide text-muted-foreground">
            Coding variants ranked by CodonFM LLR
            {scored.length > chartRows.length ? ` · top ${chartRows.length} of ${scored.length}` : ''}
          </div>
          <Plot
            data={[
              {
                type: 'bar',
                orientation: 'h',
                name: 'Missense / other',
                x: othX,
                y: labels,
                marker: { color: COLOR_OTHER, cornerradius: 3 },
                text: txt(othX),
                textposition: 'outside',
                textfont: { size: 10 },
                hovertext: hover,
                hoverinfo: 'text',
                cliponaxis: false,
              },
              {
                type: 'bar',
                orientation: 'h',
                name: 'Synonymous',
                x: synX,
                y: labels,
                marker: { color: COLOR_SYN, cornerradius: 3 },
                text: txt(synX),
                textposition: 'outside',
                textfont: { size: 10 },
                hovertext: hover,
                hoverinfo: 'text',
                cliponaxis: false,
              },
            ]}
            layout={{
              barmode: 'overlay',
              height: chartHeight,
              margin: { l: 12, r: 44, t: 6, b: 34 },
              font: { size: 11 },
              bargap: 0.35,
              xaxis: { title: { text: 'CodonFM LLR  (higher = more disruptive)' }, zeroline: true },
              yaxis: { type: 'category', automargin: true, ticksuffix: '  ' },
              showlegend: true,
              legend: { orientation: 'h', y: 1.1, x: 0 },
            }}
            config={{ displayModeBar: false, responsive: true }}
            style={{ width: '100%', height: chartHeight }}
            useResizeHandler
          />
        </div>
      )}

      <DataTable columns={cols} data={variants} />
      <p className="text-[11px] text-muted-foreground">
        Higher LLR = more disruptive. High-LLR{' '}
        <span className="font-medium text-[#b45309] dark:text-[#f59e0b]">synonymous</span> variants are
        the candidates ClinVar annotation can&apos;t call — the complement CodonFM adds.
      </p>
    </div>
  )
}
