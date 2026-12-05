<script setup lang="ts">
import { computed } from 'vue'
import { renderTex } from '../utils/math'

const props = defineProps<{
  t: string
  display?: boolean
}>()

const html = computed(() => renderTex(props.t, Boolean(props.display)))
</script>

<template>
  <span class="psfr-math" v-html="html" />
</template>
