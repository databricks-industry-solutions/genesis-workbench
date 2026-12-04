import { useMemo, useState } from 'react'
import { useMutation, useQuery } from '@tanstack/react-query'
import type { ColumnDef } from '@tanstack/react-table'

import { api } from '@/api/client'
import { DataTable } from '@/components/DataTable'
import { RunSearchSection } from '@/components/RunSearchSection'
import type { DBRunRow, ScoredVariant } from '@/types/api'
import { cn } from '@/lib/utils'

type PickerSource = 'ingestion' | 'annotation'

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
      <div>
        <h3 className="text-sm font-semibold">Score Coding Variants with CodonFM</h3>
        <p className="text-xs text-muted-foreground">
          Rank coding variants by CodonFM (Encodon-5B-CDWT) masked ref/alt codon{' '}
          <strong>log-likelihood ratio</strong> — higher LLR = more disruptive. Complements ClinVar
          annotation by flagging novel / VUS / <em>synonymous</em> coding variants it can&apos;t call.
          Leave the input table blank to score a built-in demo set (BRAF V600E, EGFR L858R).
        </p>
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

function ScoredResultsBody({ run }: { run: DBRunRow }) {
  const results = useQuery({
    queryKey: ['db', 'variant_scoring_results', run.run_id],
    queryFn: () => api.variantScoringResults(run.run_id),
    staleTime: 60_000,
  })

  const cols = useMemo<ColumnDef<ScoredVariant, unknown>[]>(
    () => [
      { id: 'id', header: 'Variant', accessorKey: 'id' },
      { id: 'gene', header: 'Gene', accessorKey: 'gene' },
      { id: 'transcript', header: 'Transcript', accessorKey: 'transcript' },
      { id: 'strand', header: 'Strand', accessorKey: 'strand' },
      {
        id: 'codon',
        header: 'Codon',
        cell: (ctx) => {
          const r = ctx.row.original
          return r.ref_codon && r.alt_codon ? `${r.ref_codon} → ${r.alt_codon}` : '—'
        },
      },
      {
        id: 'codonfm_llr',
        header: 'CodonFM LLR',
        accessorFn: (r) => (r.codonfm_llr == null ? null : r.codonfm_llr),
        cell: (ctx) => {
          const v = ctx.row.original.codonfm_llr
          return v == null ? '—' : v.toFixed(3)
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

  return (
    <div className="space-y-3 text-xs">
      <div className="text-sm">
        <strong>{results.data.total.toLocaleString()}</strong> scored variants (ranked by LLR)
      </div>
      <DataTable columns={cols} data={results.data.variants} />
      <p className="text-[11px] text-muted-foreground">
        Higher LLR = more disruptive; high-LLR <em>synonymous</em> / VUS are the candidates annotation
        can&apos;t call.
      </p>
    </div>
  )
}
