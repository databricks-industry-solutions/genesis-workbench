import { useEffect, useMemo, useState } from 'react'
import { useMutation, useQuery } from '@tanstack/react-query'
import type { ColumnDef } from '@tanstack/react-table'

import { api } from '@/api/client'
import { DataTable } from '@/components/DataTable'
import { PlotlyChart as Plot } from '@/components/PlotlyChart'
import { RunSearchSection } from '@/components/RunSearchSection'
import { InfoPopover, type ScreenInfo } from '@/components/InfoPopover'
import type { DBRunRow, GwasHit } from '@/types/api'

// Reviewed against gwas_analysis.job.yml + 03_prepare_phenotype / 04_gwas_analysis / 05_save_results.
// Glow only (no serving endpoint); the phenotype is cast to integer, so it must be 0/1 coded.
const GWAS_INFO: ScreenInfo = {
  whatItDoes:
    'Runs a genome-wide association test to find variants whose alleles track with a binary phenotype (e.g. case vs control) across a multi-sample cohort.',
  howItWorks: [
    'Prepare the phenotype table (sample ID + integer phenotype column)',
    'Keep phenotyped samples; normalize variants against the GRCh38 reference',
    'Drop variants failing the Hardy-Weinberg equilibrium cutoff',
    'Per-variant logistic regression; variants below the p-value threshold get Firth-corrected p-values',
    'Write a per-run results table and plot the top hits',
  ],
  provide: [
    'A multi-sample cohort VCF on a UC Volume (pre-filled with the sample cohort); a single-sample Variant Calling VCF will not work',
    'A phenotype CSV/TSV with a sample-ID column and an integer phenotype column',
    'Phenotype column, contigs (blank = all), HWE cutoff, and p-value threshold',
  ],
  get: [
    'Manhattan plot + top hits (top 10k variants by p-value) in the View dialog',
    'A per-run Delta table of per-variant association statistics',
  ],
  models: [
    { name: 'Glow GWAS', kind: 'in-process', purpose: 'HWE filter + logistic regression (approx-firth)', io: 'genotype VCF + phenotype → per-variant beta / SE / p-value' },
    { name: 'GRCh38 reference', purpose: 'normalize variant representation', io: 'variants + reference FASTA → normalized variants' },
  ],
  runtime: [
    'Batch — runs as a Databricks Job on a single-node CPU cluster (no GPU, no serving endpoint)',
    'Track progress in Search Past Runs below',
  ],
}

function ts(): string {
  const d = new Date()
  return `${d.getFullYear()}${String(d.getMonth() + 1).padStart(2, '0')}${String(d.getDate()).padStart(2, '0')}_${String(d.getHours()).padStart(2, '0')}${String(d.getMinutes()).padStart(2, '0')}`
}

export function GwasTab() {
  const defaults = useQuery({
    queryKey: ['genomics', 'defaults'],
    queryFn: api.diseaseBiologyDefaults,
    staleTime: Infinity,
  })

  const [vcfPath, setVcfPath] = useState('')
  const [phenoPath, setPhenoPath] = useState('')
  const [phenoCol, setPhenoCol] = useState('phenotype')
  const [contigs, setContigs] = useState('6')
  const [hwe, setHwe] = useState('0.01')
  const [pvalueThreshold, setPvalueThreshold] = useState('0.01')
  const [experiment, setExperiment] = useState('gwb_gwas')
  const [runName, setRunName] = useState(`gwas_${ts()}`)

  // Seed VCF + phenotype paths from the server-staged sample data once it
  // loads — same env vars (`GWAS_SAMPLE_VCF_PATH`, `GWAS_SAMPLE_PHENOTYPE_PATH`)
  // the page reads.
  useEffect(() => {
    if (!defaults.data) return
    const d = defaults.data.gwas
    setVcfPath((cur) => cur || d.vcf_path)
    setPhenoPath((cur) => cur || d.phenotype_path)
  }, [defaults.data])

  const [searchToken, setSearchToken] = useState(0)
  const start = useMutation({
    mutationFn: api.gwasStart,
    onSuccess: () => setSearchToken((t) => t + 1),
  })
  const canStart =
    !start.isPending &&
    vcfPath.trim() &&
    phenoPath.trim() &&
    phenoCol.trim() &&
    runName.trim()

  const runStart = () =>
    start.mutate({
      vcf_path: vcfPath,
      phenotype_path: phenoPath,
      phenotype_column: phenoCol,
      contigs,
      hwe_cutoff: hwe,
      pvalue_threshold: pvalueThreshold,
      mlflow_experiment: experiment,
      mlflow_run_name: runName,
    })

  return (
    <div className="space-y-4">
      <div className="flex items-center gap-1.5">
        <h3 className="text-sm font-semibold">Run Genome-Wide Association Analysis</h3>
        <InfoPopover title="GWAS" info={GWAS_INFO} />
      </div>

      <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
        <label className="block text-xs">
          <span className="mb-1 block uppercase tracking-wide text-muted-foreground">VCF path</span>
          <input
            value={vcfPath}
            onChange={(e) => setVcfPath(e.target.value)}
            placeholder="/Volumes/.../sample.vcf.gz"
            className="w-full rounded-md border border-border bg-background px-3 py-2 font-mono text-xs"
          />
        </label>
        <label className="block text-xs">
          <span className="mb-1 block uppercase tracking-wide text-muted-foreground">
            Phenotype CSV path
          </span>
          <input
            value={phenoPath}
            onChange={(e) => setPhenoPath(e.target.value)}
            placeholder="/Volumes/.../phenotypes.csv"
            className="w-full rounded-md border border-border bg-background px-3 py-2 font-mono text-xs"
          />
        </label>
        <label className="block text-xs">
          <span className="mb-1 block uppercase tracking-wide text-muted-foreground">
            Phenotype column
          </span>
          <input
            value={phenoCol}
            onChange={(e) => setPhenoCol(e.target.value)}
            className="w-full rounded-md border border-border bg-background px-3 py-2 text-sm"
          />
        </label>
        <label className="block text-xs">
          <span className="mb-1 block uppercase tracking-wide text-muted-foreground">
            Contigs (comma-separated, empty = all)
          </span>
          <input
            value={contigs}
            onChange={(e) => setContigs(e.target.value)}
            placeholder="chr1,chr2,…"
            className="w-full rounded-md border border-border bg-background px-3 py-2 text-sm"
          />
        </label>
        <label className="block text-xs">
          <span className="mb-1 block uppercase tracking-wide text-muted-foreground">
            HWE cutoff
          </span>
          <input
            value={hwe}
            onChange={(e) => setHwe(e.target.value)}
            className="w-full rounded-md border border-border bg-background px-3 py-2 text-sm"
          />
        </label>
        <label className="block text-xs">
          <span className="mb-1 block uppercase tracking-wide text-muted-foreground">
            p-value threshold
          </span>
          <input
            value={pvalueThreshold}
            onChange={(e) => setPvalueThreshold(e.target.value)}
            className="w-full rounded-md border border-border bg-background px-3 py-2 text-sm"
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
          {start.isPending ? 'Dispatching…' : 'Run GWAS analysis'}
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
        searchKey={['genomics', 'gwas', 'search'] as const}
        searchFn={api.gwasSearch}
        detailLabel="VCF path"
        initialText="gwas"
        viewableStatuses={['gwas_complete']}
        searchToken={searchToken}
        renderDialog={(run) => <GwasResultsBody run={run} />}
      />
    </div>
  )
}

function GwasResultsBody({ run }: { run: DBRunRow }) {
  const results = useQuery({
    queryKey: ['db', 'gwas_results', run.run_id],
    queryFn: () => api.gwasResults(run.run_id),
    staleTime: 60_000,
  })

  const columns = useMemo<ColumnDef<GwasHit, unknown>[]>(
    () => [
      { id: 'contig', header: 'Contig', accessorKey: 'contig' },
      { id: 'position', header: 'Position', accessorKey: 'position' },
      {
        id: 'pvalue',
        header: 'p-value',
        accessorFn: (r) => r.pvalue.toExponential(2),
      },
      {
        id: 'neg_log_pval',
        header: '-log10(p)',
        accessorFn: (r) => (r.neg_log_pval == null ? '—' : r.neg_log_pval.toFixed(2)),
      },
      { id: 'reference_allele', header: 'Ref', accessorKey: 'reference_allele' },
      { id: 'alternate_alleles', header: 'Alt', accessorKey: 'alternate_alleles' },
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
  const r = results.data
  if (r.total_variants === 0) {
    return (
      <div className="rounded-md border border-amber-500/40 bg-amber-500/10 p-3 text-xs text-amber-200">
        No significant results found for this run. All p-values may be NULL — this happens
        when the sample size is too small or the phenotype has insufficient variation.
      </div>
    )
  }
  return (
    <div className="space-y-3 text-xs">
      <div className="grid grid-cols-3 gap-3">
        <Metric label="Total variants" value={r.total_variants.toLocaleString()} />
        <Metric label="Significant (p<5e-8)" value={r.significant_count.toLocaleString()} />
        <Metric
          label="Min p-value"
          value={r.min_pvalue != null ? r.min_pvalue.toExponential(2) : '—'}
        />
      </div>

      {r.manhattan_points.length > 0 && (
        <div className="rounded-md border border-border bg-card p-2">
          <Plot
            data={[
              {
                type: 'scattergl',
                mode: 'markers',
                x: r.manhattan_points.map((p) => p.x),
                y: r.manhattan_points.map((p) => p.y),
                marker: { size: 3, opacity: 0.5, color: '#60a5fa' },
                hovertemplate: '%{x}<br>-log10(p)=%{y:.2f}<extra></extra>',
              } as never,
            ]}
            layout={{
              title: { text: 'GWAS Manhattan plot' },
              height: 320,
              paper_bgcolor: 'rgba(0,0,0,0)',
              plot_bgcolor: 'rgba(0,0,0,0)',
              font: { size: 11 },
              xaxis: { title: { text: 'genomic position' }, gridcolor: '#333' },
              yaxis: { title: { text: '-log10(p)' }, gridcolor: '#333' },
              shapes: [
                {
                  type: 'line',
                  xref: 'paper',
                  x0: 0,
                  x1: 1,
                  yref: 'y',
                  y0: -Math.log10(5e-8),
                  y1: -Math.log10(5e-8),
                  line: { color: '#ef4444', dash: 'dash', width: 1 },
                },
                {
                  type: 'line',
                  xref: 'paper',
                  x0: 0,
                  x1: 1,
                  yref: 'y',
                  y0: 5,
                  y1: 5,
                  line: { color: '#3b82f6', dash: 'dash', width: 1 },
                },
              ],
              margin: { l: 50, r: 20, t: 40, b: 40 },
            }}
            config={{ displaylogo: false, responsive: true }}
            style={{ width: '100%' }}
            useResizeHandler
          />
        </div>
      )}

      <details className="rounded-md border border-border">
        <summary className="cursor-pointer px-4 py-2 text-sm">
          Top hits ({r.top_hits.length})
        </summary>
        <div className="p-3">
          <DataTable columns={columns} data={r.top_hits} />
        </div>
      </details>
    </div>
  )
}

function Metric({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-md border border-border bg-muted/30 px-3 py-2">
      <div className="text-[10px] uppercase tracking-wide text-muted-foreground">{label}</div>
      <div className="text-sm font-medium">{value}</div>
    </div>
  )
}
