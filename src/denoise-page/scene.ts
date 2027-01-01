// Reads the page: which blocks can be noised (data-dn-region) and which expert's
// section (data-dn-expert) each one belongs to.

export interface Scene {
  /** Expert id -> its section element, in page order. */
  readonly sections: ReadonlyMap<string, HTMLElement>;
  /** Every region, in page order. */
  readonly regions: readonly HTMLElement[];
  /** `regionExperts[i]` is the expert id of `regions[i]`. */
  readonly regionExperts: readonly string[];
}

const EXPERT_SELECTOR = '[data-dn-expert]';
const REGION_SELECTOR = '[data-dn-region]';

export function readScene(root: ParentNode = document): Scene {
  const sectionList = [...root.querySelectorAll<HTMLElement>(EXPERT_SELECTOR)];
  const sections = new Map(sectionList.flatMap((section) => (section.dataset.dnExpert ? [[section.dataset.dnExpert, section] as const] : [])));
  // A region outside any expert's section has nobody to denoise it, so it is left as plain content.
  const owned = [...root.querySelectorAll<HTMLElement>(REGION_SELECTOR)].flatMap((region) => {
    const expert = region.closest<HTMLElement>(EXPERT_SELECTOR)?.dataset.dnExpert;
    return expert ? [{ region, expert }] : [];
  });
  return {
    sections,
    regions: owned.map(({ region }) => region),
    regionExperts: owned.map(({ expert }) => expert),
  };
}
