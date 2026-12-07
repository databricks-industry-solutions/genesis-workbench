import { Tabs } from '@/components/Tabs'
import { DeployedModelsButton } from '@/components/DeployedModelsButton'
import { GwasTab } from '@/components/GwasTab'
import { VariantAnnotationTab } from '@/components/VariantAnnotationTab'
import { VariantCallingTab } from '@/components/VariantCallingTab'
import { VariantScoringTab } from '@/components/VariantScoringTab'
import { VcfIngestionTab } from '@/components/VcfIngestionTab'

export function GenomicsPage() {
  return (
    <div className="space-y-6 px-8 py-8">
      <Tabs
        rightAccessory={<DeployedModelsButton module="genomics" />}
        tabs={[
          {
            id: 'variant_calling',
            label: 'Variant Calling',
            content: <VariantCallingTab />,
          },
          {
            id: 'ingestion',
            label: 'VCF Ingestion',
            content: <VcfIngestionTab />,
          },
          {
            id: 'annotation',
            label: 'Variant Annotation',
            content: <VariantAnnotationTab />,
          },
          {
            id: 'variant_scoring',
            label: 'Variant Scoring',
            content: <VariantScoringTab />,
          },
          {
            id: 'gwas',
            label: 'GWAS',
            content: <GwasTab />,
          },
        ]}
      />
    </div>
  )
}
