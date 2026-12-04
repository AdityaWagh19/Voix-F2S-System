"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";

import {
  createJob,
  deleteJob,
  getCapabilities,
  getHealth,
  getJob,
} from "@/lib/api";

export const voixKeys = {
  health: ["voix", "health"] as const,
  capabilities: ["voix", "capabilities"] as const,
  job: (jobId: string) => ["voix", "job", jobId] as const,
};

export function useHealth() {
  return useQuery({
    queryKey: voixKeys.health,
    queryFn: getHealth,
    refetchInterval: 15_000,
    staleTime: 5_000,
  });
}

export function useCapabilities() {
  return useQuery({
    queryKey: voixKeys.capabilities,
    queryFn: getCapabilities,
    staleTime: Number.POSITIVE_INFINITY,
  });
}

export function useJob(jobId: string | null) {
  return useQuery({
    queryKey: voixKeys.job(jobId ?? "none"),
    queryFn: () => getJob(jobId as string),
    enabled: Boolean(jobId),
    retry: false,
    staleTime: 0,
    gcTime: 5 * 60 * 1000,
    refetchInterval: (query) => {
      const status = query.state.data?.status;
      return status === "queued" || status === "running" ? 500 : false;
    },
  });
}

export function useCreateJob() {
  const queryClient = useQueryClient();

  return useMutation({
    mutationFn: createJob,
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: voixKeys.health });
    },
  });
}

export function useDeleteJob() {
  const queryClient = useQueryClient();

  return useMutation({
    mutationFn: (jobId: string) => deleteJob(jobId),
    onSuccess: (_, jobId) => {
      queryClient.removeQueries({ queryKey: voixKeys.job(jobId) });
      void queryClient.invalidateQueries({ queryKey: voixKeys.health });
    },
  });
}
