import LandingNav from '../components/landing/LandingNav';
import LandingHero from '../components/landing/LandingHero';
import LandingCoreBand from '../components/landing/LandingCoreBand';
import DashboardPreview from '../components/landing/DashboardPreview';
import ThreeEnginesSection from '../components/landing/ThreeEnginesSection';
import CapabilitiesSection from '../components/landing/CapabilitiesSection';
import HowItWorksSection from '../components/landing/HowItWorksSection';
import IntelligenceShowcaseSection from '../components/landing/IntelligenceShowcaseSection';
import LandingCtaSection from '../components/landing/LandingCtaSection';
import LandingFooter from '../components/landing/LandingFooter';
import { MemphisSceneBackdrop } from '../../components/ui';

export default function LandingPage() {
  return (
    <div className="min-h-screen bg-[#F5EFE2] text-[#17140D]">
      <a href="#main-content" className="skip-link">
        Skip to main content
      </a>

      <LandingNav />

      <main id="main-content" className="overflow-x-clip">
        <LandingHero />
        <LandingCoreBand />
        <DashboardPreview />
        <div className="relative overflow-x-hidden">
          <MemphisSceneBackdrop variant="landing-band" />
          <div className="relative z-10">
            <ThreeEnginesSection />
            <CapabilitiesSection />
          </div>
        </div>
        <HowItWorksSection />
        <div className="relative overflow-x-hidden">
          <MemphisSceneBackdrop variant="landing-band" />
          <div className="relative z-10">
            <IntelligenceShowcaseSection />
            <LandingCtaSection />
          </div>
        </div>
      </main>

      <LandingFooter />
    </div>
  );
}
