import { useEffect, useState } from 'react'
import { useMutation, useQuery } from '@tanstack/react-query'

import { api } from '@/api/client'
import { RunSearchSection } from '@/components/RunSearchSection'
import { InfoPopover, type ScreenInfo } from '@/components/InfoPopover'
import type { DBRunRow, VariantCallingPickerRow } from '@/types/api'

// Reviewed against vcf_ingestion_workflow.job.yml + 01_vcf_to_delta.py.
const VCF_INGESTION_INFO: ScreenInfo = {
  whatItDoes:
    'Converts a VCF file (single- or multi-sample) into a Delta table with Glow, so it can be queried and used as input to downstream genomics workflows.',
  howItWorks: [
    'Read the VCF with Glow’s VCF reader',
    'Overwrite the named Delta table with the variants',
    'Log the row count and output table on the MLflow run; mark ingestion_complete',
  ],
  provide: [
    'A VCF path on a UC Volume, OR pick a completed Variant Calling run to fill it (uses that run’s output VCF)',
    'Output table name (written under the module’s catalog.schema)',
    'Experiment and run name',
  ],
  get: [
    'A Delta table catalog.schema.<output table name> in the Glow VCF schema',
    'Completed ingestions appear in the Variant Annotation “pick a VCF Ingestion run” picker',
  ],
  models: [
    { name: 'Glow VCF reader', kind: 'in-process', purpose: 'parse VCF records into Spark rows', io: 'VCF file → Delta table rows' },
  ],
  runtime: [
    'Batch — runs as a Databricks Job on a single-node CPU cluster (no GPU, no serving endpoint)',
    'Re-running with an existing output table name overwrites that table',
    'Track progress in Search Past Runs below',
  ],
}

function ts(): string {
  const d = new Date()
  return `${d.getFullYear()}${String(d.getMonth() + 1).padStart(2, '0')}${String(d.getDate()).padStart(2, '0')}_${String(d.getHours()).padStart(2, '0')}${String(d.getMinutes()).padStart(2, '0')}`
}

export function VcfIngestionTab() {
  const defaults = useQuery({
    queryKey: ['genomics', 'defaults'],
    queryFn: api.diseaseBiologyDefaults,
    staleTime: Infinity,
  })

  // Pick a completed variant-calling run to seed the VCF path — mirrors the
  // GwasTab pattern. Lets the user chain VCF Ingestion onto an upstream
  // Variant Calling run without copy-pasting the output_vcf path.
  const picker = useQuery({
    queryKey: ['genomics', 'variant_calling', 'successful'],
    queryFn: api.variantCallingSuccessful,
    staleTime: 60_000,
  })

  const [selectedVcRun, setSelectedVcRun] = useState<string>('')
  const [vcfPath, setVcfPath] = useState('')
  const [tableName, setTableName] = useState(`variants_${ts()}`)
  const [experiment, setExperiment] = useState('gwb_vcf_ingestion')
  const [runName, setRunName] = useState(`vcf_ingestion_${ts()}`)

  // Seed the VCF path with the BRCA pathogenic sample shipped during the
  // genomics deploy — same default used for
  // one-click demo runs.
  useEffect(() => {
    if (!defaults.data) return
    setVcfPath((cur) => cur || defaults.data!.vcf_ingestion.vcf_path)
  }, [defaults.data])

  // When the user picks a VC run, slot its output VCF into the path field.
  useEffect(() => {
    if (!selectedVcRun || !picker.data) return
    const row = picker.data.runs.find((r) => r.run_id === selectedVcRun)
    if (row?.output_vcf) setVcfPath(row.output_vcf)
  }, [selectedVcRun, picker.data])

  const [searchToken, setSearchToken] = useState(0)
  const start = useMutation({
    mutationFn: api.vcfIngestionStart,
    onSuccess: () => setSearchToken((t) => t + 1),
  })
  const canStart =
    !start.isPending && vcfPath.trim() && tableName.trim() && runName.trim()

  const runStart = () =>
    start.mutate({
      vcf_path: vcfPath,
      output_table_name: tableName,
      mlflow_experiment: experiment,
      mlflow_run_name: runName,
    })

  return (
    <div className="space-y-4">
      <div className="flex items-center gap-1.5">
        <h3 className="text-sm font-semibold">Convert a VCF File into a Delta Table</h3>
        <InfoPopover title="VCF Ingestion" info={VCF_INGESTION_INFO} />
      </div>

      {picker.data && picker.data.runs.length > 0 && (
        <label className="block text-xs">
          <span className="mb-1 block uppercase tracking-wide text-muted-foreground">
            Use VCF from a completed Variant Calling run
          </span>
          <select
            value={selectedVcRun}
            onChange={(e) => setSelectedVcRun(e.target.value)}
            className="w-full max-w-xl rounded-md border border-border bg-background px-3 py-2 text-sm"
          >
            <option value="">— pick a run —</option>
            {picker.data.runs.map((r: VariantCallingPickerRow) => (
              <option key={r.run_id} value={r.run_id}>
                {r.run_name} · {r.experiment_name}
              </option>
            ))}
          </select>
        </label>
      )}

      <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
        <label className="block text-xs">
          <span className="mb-1 block uppercase tracking-wide text-muted-foreground">VCF path</span>
          <input
            value={vcfPath}
            onChange={(e) => setVcfPath(e.target.value)}
            placeholder="/Volumes/.../cohort.vcf.gz"
            className="w-full rounded-md border border-border bg-background px-3 py-2 font-mono text-xs"
          />
        </label>
        <label className="block text-xs">
          <span className="mb-1 block uppercase tracking-wide text-muted-foreground">
            Output table name
          </span>
          <input
            value={tableName}
            onChange={(e) => setTableName(e.target.value)}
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
          {start.isPending ? 'Dispatching…' : 'Run VCF ingestion'}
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
        searchKey={['genomics', 'vcf_ingestion', 'search'] as const}
        searchFn={api.vcfIngestionSearch}
        detailLabel="VCF path"
        initialText="vcf_ingestion"
        viewableStatuses={['ingestion_complete']}
        searchToken={searchToken}
        renderDialog={(run) => <VcfIngestionDetailsBody run={run} />}
      />
    </div>
  )
}

function VcfIngestionDetailsBody({ run }: { run: DBRunRow }) {
  const details = useQuery({
    queryKey: ['db', 'run_details', run.run_id],
    queryFn: () => api.diseaseBiologyRunDetails(run.run_id),
    staleTime: 30_000,
  })
  if (details.isLoading) return <div className="text-sm text-muted-foreground">Loading…</div>
  if (details.error)
    return (
      <div className="rounded-md border border-destructive/40 bg-destructive/10 p-3 text-sm text-destructive">
        {String(details.error)}
      </div>
    )
  if (!details.data) return null
  const d = details.data
  return (
    <div className="space-y-3 text-xs">
      <div className="grid grid-cols-2 gap-3">
        <div className="rounded-md border border-border bg-muted/30 px-3 py-2">
          <div className="text-[10px] uppercase tracking-wide text-muted-foreground">Status</div>
          <div className="text-sm font-medium">{d.job_status || d.status}</div>
        </div>
        <div className="rounded-md border border-border bg-muted/30 px-3 py-2">
          <div className="text-[10px] uppercase tracking-wide text-muted-foreground">
            Job Run ID
          </div>
          <div className="text-sm font-medium">{d.job_run_id || '—'}</div>
        </div>
      </div>
      <div className="rounded-md border border-border bg-card p-3">
        <div className="mb-2 text-[10px] font-medium uppercase tracking-wide text-muted-foreground">
          Inputs / outputs
        </div>
        <dl className="space-y-1">
          <KV label="VCF path" value={d.params.vcf_path} />
          <KV label="Output table" value={d.tags.output_table || d.params.output_table_name} />
        </dl>
      </div>
    </div>
  )
}

function KV({ label, value }: { label: string; value: string | undefined }) {
  return (
    <div className="flex justify-between gap-3">
      <dt className="text-muted-foreground">{label}</dt>
      <dd className="font-mono break-all text-right">{value || '—'}</dd>
    </div>
  )
}
