'use client';

import { useEffect, useState, type ReactNode } from 'react';
import Sidebar from '../Sidebar';
import Topbar from '../Topbar';
import {
  clearAuthToken,
  fetchCurrentUser,
  fetchHealth,
  getAuthToken,
} from '../../lib/api';
import { MemphisSceneBackdrop } from '../../components/ui';
import type { UserPublic } from '../../types/roadguard';

export default function AppShell({
  children,
}: {
  children: ReactNode;
}) {
  const [backendStatus, setBackendStatus] = useState<string>('CONNECTING');
  const [currentUser, setCurrentUser] = useState<UserPublic | null>(null);
  const [mobileNavOpen, setMobileNavOpen] = useState<boolean>(false);

  useEffect(() => {
    let active = true;
    const ctrl = new AbortController();

    fetchHealth({ signal: ctrl.signal, timeoutMs: 8000 })
      .then((res) => {
        if (!active) return;
        const h = res.data ?? null;
        setBackendStatus(h?.overall_status ?? res.status);
      })
      .catch(() => {
        if (!active) return;
        setBackendStatus('OFFLINE');
      });

    if (getAuthToken()) {
      fetchCurrentUser({ signal: ctrl.signal })
        .then((res) => {
          if (active && res.data) setCurrentUser(res.data);
        })
        .catch(() => {
          clearAuthToken();
          if (active) setCurrentUser(null);
        });
    }

    return () => {
      active = false;
      ctrl.abort();
    };
  }, []);

  return (
    <div className="dashboard-shell">
      <a href="#main-content" className="skip-link">
        Skip to main content
      </a>

      <Sidebar
        backendStatus={backendStatus}
        mobileOpen={mobileNavOpen}
        onCloseMobile={() => setMobileNavOpen(false)}
      />

      <div className="main-area overflow-x-clip">
        <MemphisSceneBackdrop variant="workspace" />
        <Topbar
          currentUser={currentUser}
          onUserChange={setCurrentUser}
          backendStatus={backendStatus}
          onOpenMobileNav={() => setMobileNavOpen(true)}
        />
        <main id="main-content" className="content">
          {children}
        </main>
      </div>
    </div>
  );
}
