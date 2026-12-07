"use client";

import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { useState } from "react";
import { Toaster } from "sonner";

export function Providers({ children }: { children: React.ReactNode }) {
  const [queryClient] = useState(
    () =>
      new QueryClient({
        defaultOptions: {
          queries: {
            retry: 1,
            refetchOnWindowFocus: false,
            staleTime: 5_000,
          },
        },
      }),
  );

  return (
    <QueryClientProvider client={queryClient}>
      {children}
      <Toaster
        position="bottom-right"
        offset={24}
        mobileOffset={16}
        visibleToasts={3}
        closeButton
        toastOptions={{
          classNames: {
            toast:
              "!rounded-[4px] !border !border-mist !bg-white !font-sans !text-carbon !shadow-none",
            title: "!text-body-sm !font-medium",
            description: "!text-body-sm !text-slate",
            actionButton:
              "!rounded-[4px] !bg-carbon !font-sans !text-white !text-body-sm",
            cancelButton:
              "!rounded-[4px] !bg-ash !font-sans !text-carbon !text-body-sm",
            closeButton: "!border-mist !bg-white !text-slate",
            error: "!border-error/30",
            success: "!border-success/30",
            warning: "!border-warning/30",
            info: "!border-mist",
          },
        }}
      />
    </QueryClientProvider>
  );
}
